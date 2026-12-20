export const DEFAULT_AUDIO_CONSTRAINTS = {
    channelCount: 1,
    echoCancellation: false,
    noiseSuppression: false,
    autoGainControl: false,
};

export async function requestMicrophoneStream(
    audioConstraints = DEFAULT_AUDIO_CONSTRAINTS
) {
    if (!navigator?.mediaDevices?.getUserMedia) {
        const unsupported = new Error(
            "navigator.mediaDevices.getUserMedia is not available in this browser context."
        );
        unsupported.name = "NotSupportedError";
        throw unsupported;
    }

    try {
        return await navigator.mediaDevices.getUserMedia({
            audio: audioConstraints,
            video: false,
        });
    } catch (error) {
        if (
            error?.name === "OverconstrainedError" ||
            error?.name === "ConstraintNotSatisfiedError"
        ) {
            return await navigator.mediaDevices.getUserMedia({
                audio: true,
                video: false,
            });
        }
        throw error;
    }
}

export function formatMicrophoneError(error) {
    const errorName = error?.name || "UnknownError";
    const rawMessage = error?.message || "";
    const technicalDetails = rawMessage
        ? `${errorName}: ${rawMessage}`
        : errorName;

    switch (errorName) {
        case "NotFoundError":
        case "DevicesNotFoundError":
            return {
                message:
                    "No microphone found. Connect one or enable it in system sound settings, then Retry.",
                errorName,
                technicalDetails,
            };

        case "NotAllowedError":
        case "PermissionDeniedError":
            return {
                message:
                    "Microphone blocked. Allow it in the browser address-bar lock icon and system privacy settings, then Retry.",
                errorName,
                technicalDetails,
            };

        case "NotReadableError":
        case "TrackStartError":
            return {
                message:
                    "Microphone is in use by another app. Close it and Retry.",
                errorName,
                technicalDetails,
            };

        case "OverconstrainedError":
        case "ConstraintNotSatisfiedError":
            return {
                message:
                    "Microphone does not support the requested audio settings. Check your device and Retry.",
                errorName,
                technicalDetails,
            };

        default:
            return {
                message:
                    "Microphone could not be started. Check your audio device settings, then Retry.",
                errorName,
                technicalDetails,
            };
    }
}
