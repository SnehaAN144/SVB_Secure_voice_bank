class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor() {
        super();

        this.windowBuffer = [];
        this.windowSampleCount = 0;

        this.streamBuffer = [];
        this.streamSampleCount = 0;

        this.port.onmessage = (event) => {
            if (event.data === "reset") {
                this.windowBuffer = [];
                this.windowSampleCount = 0;
                this.streamBuffer = [];
                this.streamSampleCount = 0;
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

    process(inputs) {
        const input = inputs[0];

        if (!input || !input[0]) {
            return true;
        }

        const channel = input[0];
        const copyForWindow = new Float32Array(channel);
        const copyForStream = new Float32Array(channel);

        // 1. Streaming ~200 ms PCM frames for low-latency CallShield STT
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

        // 2. 4-second windows for DF-Arena 1B voice detection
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