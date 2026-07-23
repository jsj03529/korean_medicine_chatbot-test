import { apiFetch } from "@/lib/api-client";
import { getOrCreateClientSession, writeSessionCookie } from "@/lib/session-cookie";
import type { ChatMessage, ChatSession } from "@/types/chat";

export async function startNewSession(): Promise<ChatSession> {
  const session = await apiFetch<ChatSession>("/api/chat/sessions", {
    method: "POST",
    body: JSON.stringify({})
  });
  writeSessionCookie(session.id);
  return session;
}

export function getCurrentSession(): ChatSession {
  return getOrCreateClientSession();
}

export async function getSuggestedQuestions() {
  const response = await apiFetch<{ questions: string[] }>("/api/chat/suggested-questions");
  return response.questions;
}

export function createWelcomeMessage(sessionId: string): ChatMessage {
  return {
    id: crypto.randomUUID(),
    sessionId,
    role: "assistant",
    content:
      "안녕하세요. 병원 공개 안내와 준비된 근거 자료를 바탕으로 답변합니다. 실제 진료 판단이나 처방은 담당 의료진과 상담해야 합니다.",
    createdAt: new Date().toISOString()
  };
}

export async function sendMessage(sessionId: string, content: string): Promise<ChatMessage> {
  const response = await apiFetch<{ message: ChatMessage }>("/api/chat/messages", {
    method: "POST",
    credentials: "include",
    body: JSON.stringify({ sessionId, content })
  });
  return response.message;
}
