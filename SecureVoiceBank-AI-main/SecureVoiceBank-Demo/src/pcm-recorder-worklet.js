class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor() {
        super();

        this.windowBuffer = [];
        this.windowSampleCount = 0;

        this.streamBuffer = [];
        this.streamSampleCount = 0;

        this.liveBuffer = [];
        this.liveFrameCount = 0;
        this.liveChannels = 1;
        this.liveSeq = 0;

        this.port.onmessage = (event) => {
            if (event.data === "reset") {
                this.windowBuffer = [];
                this.windowSampleCount = 0;
                this.streamBuffer = [];
                this.streamSampleCount = 0;
                this.liveBuffer = [];
                this.liveFrameCount = 0;
                this.liveSeq = 0;
            } else if (event.data === "flush") {
                if (this.liveFrameCount > 0) {
                    const remaining = this._combine(
                        this.liveBuffer,
                        this.liveFrameCount * this.liveChannels
                    );
                    const stats = this._computeStats(remaining);
                    const seq = this.liveSeq++;
                    this.port.postMessage(
                        {
                            type: "live_pcm",
                            seq,
                            channels: this.liveChannels,
                            samples: remaining,
                            sampleRate,
                            rms: stats.rms,
                            rmsDbfs: stats.rmsDbfs,
                            peakDbfs: stats.peakDbfs,
                            clippedSamples: stats.clippedSamples,
                            flushed: true,
                        },
                        [remaining.buffer]
                    );
                    this.liveBuffer = [];
                    this.liveFrameCount = 0;
                }
            }
        };
    }

    _computeStats(samples) {
        if (!samples || samples.length === 0) {
            return { rms: 0, rmsDbfs: -100, peakDbfs: -100, clippedSamples: 0 };
        }
        let sumSq = 0;
        let peak = 0;
        let clipped = 0;
        for (let i = 0; i < samples.length; i++) {
            const v = samples[i];
            sumSq += v * v;
            const a = Math.abs(v);
            if (a > peak) peak = a;
            if (a >= 0.985) clipped++;
        }
        const rms = Math.sqrt(sumSq / samples.length);
        const rmsDbfs = Math.max(-100, 20 * Math.log10(Math.max(rms, 1e-12)));
        const peakDbfs = Math.max(-100, 20 * Math.log10(Math.max(peak, 1e-12)));
        return { rms, rmsDbfs, peakDbfs, clippedSamples: clipped };
    }

    _combine(buffers, totalSamples) {
        const combined = new Float32Array(totalSamples);
        let offset = 0;
        for (const chunk of buffers) {
            combined.set(chunk, offset);
            offset += chunk.length;
        }
        return combined;
    }

    /**
     * Preserve up to 2 stereo channels interleaved for backend delay-aligned MRC downmix
     * (prevents naive (L+R)/2 dual-mic laptop array comb-filtering!).
     * For >2 channels, select the highest-energy active channel cleanly.
     */
    _extractLiveChannels(input) {
        const numChannels = input.length;
        const first = input[0];
        if (!first || first.length === 0) {
            return null;
        }
        const frames = first.length;
        if (numChannels === 1) {
            return { channels: 1, frames, data: new Float32Array(first) };
        }
        if (numChannels === 2 && input[1] && input[1].length === frames) {
            const interleaved = new Float32Array(frames * 2);
            const ch0 = input[0];
            const ch1 = input[1];
            for (let i = 0; i < frames; i++) {
                interleaved[i * 2] = ch0[i];
                interleaved[i * 2 + 1] = ch1[i];
            }
            return { channels: 2, frames, data: interleaved };
        }
        // >2 channels: select strongest active channel
        let bestIdx = 0;
        let bestEnergy = -1;
        for (let c = 0; c < numChannels; c++) {
            const cd = input[c];
            if (!cd) continue;
            let e = 0;
            for (let i = 0; i < cd.length; i++) e += cd[i] * cd[i];
            if (e > bestEnergy) {
                bestEnergy = e;
                bestIdx = c;
            }
        }
        return { channels: 1, frames, data: new Float32Array(input[bestIdx]) };
    }

    _downmixMonoLegacy(input) {
        const numChannels = input.length;
        const first = input[0];
        if (!first) return null;
        const length = first.length;
        if (numChannels === 1) return new Float32Array(first);
        // Pick higher-energy channel for VoIP legacy paths when channels have phase offset
        let bestIdx = 0;
        let bestEnergy = -1;
        for (let ch = 0; ch < numChannels; ch++) {
            const chData = input[ch];
            if (!chData) continue;
            let e = 0;
            for (let i = 0; i < length; i++) e += chData[i] * chData[i];
            if (e > bestEnergy) {
                bestEnergy = e;
                bestIdx = ch;
            }
        }
        return new Float32Array(input[bestIdx]);
    }

    process(inputs) {
        const input = inputs[0];

        if (!input || !input[0]) {
            return true;
        }

        const liveExtracted = this._extractLiveChannels(input);
        const mono = this._downmixMonoLegacy(input);
        if (!liveExtracted || !mono || mono.length === 0) {
            return true;
        }

        // If channel count changes mid-stream, flush/reset live buffer cleanly
        if (this.liveFrameCount > 0 && liveExtracted.channels !== this.liveChannels) {
            this.liveBuffer = [];
            this.liveFrameCount = 0;
        }
        this.liveChannels = liveExtracted.channels;

        // 1. Continuous lossless ~250 ms Float32 PCM frames with sequence numbers for WS /ws/live-detect
        this.liveBuffer.push(liveExtracted.data);
        this.liveFrameCount += liveExtracted.frames;

        const liveTargetFrames = Math.max(2048, Math.round(sampleRate * 0.25));
        if (this.liveFrameCount >= liveTargetFrames) {
            const totalSamples = this.liveFrameCount * this.liveChannels;
            const targetSamples = liveTargetFrames * this.liveChannels;
            const combined = this._combine(this.liveBuffer, totalSamples);
            const liveChunk = combined.slice(0, targetSamples);
            const stats = this._computeStats(liveChunk);
            const seq = this.liveSeq++;

            this.port.postMessage(
                {
                    type: "live_pcm",
                    seq,
                    channels: this.liveChannels,
                    samples: liveChunk,
                    sampleRate,
                    rms: stats.rms,
                    rmsDbfs: stats.rmsDbfs,
                    peakDbfs: stats.peakDbfs,
                    clippedSamples: stats.clippedSamples,
                    flushed: false,
                },
                [liveChunk.buffer]
            );

            const remaining = combined.slice(targetSamples);
            this.liveBuffer = remaining.length > 0 ? [remaining] : [];
            this.liveFrameCount = remaining.length / this.liveChannels;
        }

        // 2. Streaming ~200 ms PCM frames preserved for low-latency CallShield STT (VoIP)
        const copyForStream = new Float32Array(mono);
        this.streamBuffer.push(copyForStream);
        this.streamSampleCount += copyForStream.length;

        const streamTarget = Math.max(1600, Math.round(sampleRate * 0.2));
        if (this.streamSampleCount >= streamTarget) {
            const combined = this._combine(this.streamBuffer, this.streamSampleCount);
            const streamChunk = combined.slice(0, streamTarget);
            const stats = this._computeStats(streamChunk);

            this.port.postMessage(
                {
                    type: "stream",
                    samples: streamChunk,
                    sampleRate,
                    rms: stats.rms,
                },
                [streamChunk.buffer]
            );

            const remaining = combined.slice(streamTarget);
            this.streamBuffer = remaining.length > 0 ? [remaining] : [];
            this.streamSampleCount = remaining.length;
        }

        // 3. 4-second windows preserved for VoIP compatibility
        const copyForWindow = new Float32Array(mono);
        this.windowBuffer.push(copyForWindow);
        this.windowSampleCount += copyForWindow.length;

        const targetSamples = sampleRate * 4;
        if (this.windowSampleCount >= targetSamples) {
            const combined = this._combine(this.windowBuffer, this.windowSampleCount);
            const fourSecondSamples = combined.slice(0, targetSamples);
            const stats = this._computeStats(fourSecondSamples);

            this.port.postMessage(
                {
                    type: "audio",
                    samples: fourSecondSamples,
                    sampleRate,
                    rms: stats.rms,
                },
                [fourSecondSamples.buffer]
            );

            const remaining = combined.slice(targetSamples);
            this.windowBuffer = remaining.length > 0 ? [remaining] : [];
            this.windowSampleCount = remaining.length;
        }

        return true;
    }
}

registerProcessor(
    "pcm-recorder-processor",
    PCMRecorderProcessor
);
