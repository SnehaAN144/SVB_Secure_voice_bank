import {
    parseStoredJson,
    removeStorageItem,
    setStorageItem,
} from "./storage.js";

const HISTORY_KEY = "securevoicebank_detection_history";
const SETTINGS_KEY = "securevoicebank_settings";

function readSettings() {
    const parsed = parseStoredJson(SETTINGS_KEY, null);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        return {};
    }
    return parsed;
}

export function getHistory() {
    const parsed = parseStoredJson(HISTORY_KEY, []);
    if (!Array.isArray(parsed)) {
        return [];
    }
    return parsed.filter((item) => item && typeof item === "object");
}


export function saveHistory(entry) {
    try {
        const history = getHistory();

        const newEntry = {
            id: Date.now(),
            timestamp: new Date().toISOString(),
            ...entry,
        };

        const updatedHistory = [
            newEntry,
            ...history,
        ];

        setStorageItem(HISTORY_KEY, JSON.stringify(updatedHistory));

        window.dispatchEvent(new Event("securevoicebank-history-updated"));

        return newEntry;

    } catch (error) {
        console.error("Could not save SecureVoiceBank history:", error);
        return null;
    }
}


export function clearHistory() {
    removeStorageItem(HISTORY_KEY);

    window.dispatchEvent(
        new Event("securevoicebank-history-updated")
    );
}


export function isHistoryAutoSaveEnabled() {
    return readSettings().autoSaveHistory !== false;
}

export function isConfidenceVisible() {
    return readSettings().showConfidence !== false;
}