import type { ChatSession } from "@/types/chat";

export const CHAT_SESSION_COOKIE = "kanpo_chat_session_id";

const COOKIE_MAX_AGE_SECONDS = 60 * 60 * 24 * 30;

export function createSessionId() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }

  return `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function readSessionIdFromCookie() {
  if (typeof document === "undefined") {
    return null;
  }

  const found = document.cookie
    .split("; ")
    .find((row) => row.startsWith(`${CHAT_SESSION_COOKIE}=`));

  return found ? decodeURIComponent(found.split("=")[1]) : null;
}

export function writeSessionCookie(sessionId: string) {
  if (typeof document === "undefined") {
    return;
  }

  document.cookie = `${CHAT_SESSION_COOKIE}=${encodeURIComponent(
    sessionId
  )}; path=/; max-age=${COOKIE_MAX_AGE_SECONDS}; samesite=lax`;
}

export function createClientSession(): ChatSession {
  const id = createSessionId();
  writeSessionCookie(id);

  return {
    id,
    startedAt: new Date().toISOString()
  };
}

export function getOrCreateClientSession(): ChatSession {
  const existingId = readSessionIdFromCookie();

  if (existingId) {
    return {
      id: existingId,
      startedAt: new Date().toISOString()
    };
  }

  return createClientSession();
}
