const API_BASE_URL = (
    import.meta?.env?.VITE_API_BASE_URL || ""
).replace(/\/$/, "");

const WS_BASE_URL = (
    import.meta?.env?.VITE_WS_BASE_URL || ""
).replace(/\/$/, "");

export function getApiUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    return `${API_BASE_URL}${normalizedPath}`;
}

export function getWsUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;

    if (WS_BASE_URL) {
        return `${WS_BASE_URL}${normalizedPath}`;
    }

    const protocol =
        window.location.protocol === "https:" ? "wss:" : "ws:";

    return `${protocol}//${window.location.host}${normalizedPath}`;
}
