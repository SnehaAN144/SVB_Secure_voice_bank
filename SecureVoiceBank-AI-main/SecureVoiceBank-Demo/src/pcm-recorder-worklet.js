class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor() {
        super();

        this.windowBuffer = [];
        this.windowSampleCount = 0;

        this.streamBuffer = [];
        this.streamSampleCount = 0;

        this.liveBuffer = [];
        this.liveSampleCount = 0;

        this.port.onmessage = (event) => {
            if (event.data === "reset") {
                this.windowBuffer = [];
                this.windowSampleCount = 0;
                this.streamBuffer = [];
                this.streamSampleCount = 0;
                this.liveBuffer = [];
                this.liveSampleCount = 0;
            } else if (event.data === "flush") {
                if (this.liveSampleCount > 0) {
                    const remaining = this._combine(
                        this.liveBuffer,
                        this.liveSampleCount
                    );
                    const rms = this._computeRms(remaining);
                    this.port.postMessage(
                        {
                            type: "live_pcm",
                            samples: remaining,
                            sampleRate,
                            rms,
                            flushed: true,
                        },
                        [remaining.buffer]
                    );
                    this.liveBuffer = [];
                    this.liveSampleCount = 0;
                }
            }
        };
    }

    _computeRms(samples) {
        if (!samples || samples.length === 0) {
            return 0;
        }
        let sumSq = 0;
        for (let i = 0; i < samples.length; i++) {
            const v = samples[i];
            sumSq += v * v;
        }
        return Math.sqrt(sumSq / samples.length);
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

    _downmixMono(input) {
        const numChannels = input.length;
        const first = input[0];
        if (!first) {
            return null;
        }
        const length = first.length;
        if (numChannels === 1) {
            return new Float32Array(first);
        }
        // Average all active channels cleanly so stereo/right-only interfaces never drop signal.
        const mono = new Float32Array(length);
        const scale = 1.0 / numChannels;
        for (let ch = 0; ch < numChannels; ch++) {
            const chData = input[ch];
            if (!chData) {
                continue;
            }
            for (let i = 0; i < length; i++) {
                mono[i] += chData[i] * scale;
            }
        }
        return mono;
    }

    process(inputs) {
        const input = inputs[0];

        if (!input || !input[0]) {
            return true;
        }

        const mono = this._downmixMono(input);
        if (!mono || mono.length === 0) {
            return true;
        }

        const copyForLive = new Float32Array(mono);
        const copyForStream = new Float32Array(mono);
        const copyForWindow = new Float32Array(mono);

        // 1. Continuous lossless ~250 ms Float32 PCM frames for WS /ws/live-detect
        this.liveBuffer.push(copyForLive);
        this.liveSampleCount += copyForLive.length;

        const liveTarget = Math.max(2048, Math.round(sampleRate * 0.25));
        if (this.liveSampleCount >= liveTarget) {
            const combined = this._combine(this.liveBuffer, this.liveSampleCount);
            const liveChunk = combined.slice(0, liveTarget);
            const rms = this._computeRms(liveChunk);

            this.port.postMessage(
                {
                    type: "live_pcm",
                    samples: liveChunk,
                    sampleRate,
                    rms,
                    flushed: false,
                },
                [liveChunk.buffer]
            );

            const remaining = combined.slice(liveTarget);
            this.liveBuffer = remaining.length > 0 ? [remaining] : [];
            this.liveSampleCount = remaining.length;
        }

        // 2. Streaming ~200 ms PCM frames for low-latency CallShield STT (VoIP)
        this.streamBuffer.push(copyForStream);
        this.streamSampleCount += copyForStream.length;

        const streamTarget = Math.max(1600, Math.round(sampleRate * 0.2));
        if (this.streamSampleCount >= streamTarget) {
            const combined = this._combine(this.streamBuffer, this.streamSampleCount);
            const streamChunk = combined.slice(0, streamTarget);
            const rms = this._computeRms(streamChunk);

            this.port.postMessage(
                {
                    type: "stream",
                    samples: streamChunk,
                    sampleRate,
                    rms,
                },
                [streamChunk.buffer]
            );

            const remaining = combined.slice(streamTarget);
            this.streamBuffer = remaining.length > 0 ? [remaining] : [];
            this.streamSampleCount = remaining.length;
        }

        // 3. 4-second windows preserved for VoIP compatibility
        this.windowBuffer.push(copyForWindow);
        this.windowSampleCount += copyForWindow.length;

        const targetSamples = sampleRate * 4;

        if (this.windowSampleCount >= targetSamples) {
            const combined = this._combine(this.windowBuffer, this.windowSampleCount);
            const fourSecondSamples = combined.slice(0, targetSamples);
            const rms = this._computeRms(fourSecondSamples);

            this.port.postMessage(
                {
                    type: "audio",
                    samples: fourSecondSamples,
                    sampleRate,
                    rms,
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
