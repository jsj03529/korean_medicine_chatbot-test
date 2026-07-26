"use client";

import {
  ArrowUp,
  Bot,
  Building2,
  Clock3,
  LayoutDashboard,
  MessageSquareText,
  PanelLeftClose,
  PanelLeftOpen,
  PhoneCall,
  Plus,
  Sparkles
} from "lucide-react";
import Link from "next/link";
import { FormEvent, useEffect, useRef, useState } from "react";
import { HospitalBrand } from "@/components/HospitalBrand";
import { CHATBOT_NAME } from "@/lib/branding";
import {
  createWelcomeMessage,
  getCurrentSession,
  getSuggestedQuestions,
  sendMessage,
  startNewSession
} from "@/services/chat-service";
import type { ChatContact, ChatMessage, ChatSession } from "@/types/chat";

export function ChatExperience() {
  const [session, setSession] = useState<ChatSession | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isSending, setIsSending] = useState(false);
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [suggestedQuestions, setSuggestedQuestions] = useState<string[]>([]);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const showStarter = messages.length <= 1;

  useEffect(() => {
    window.requestAnimationFrame(() => {
      const currentSession = getCurrentSession();
      setSession(currentSession);
      setMessages([createWelcomeMessage(currentSession.id)]);
    });
    void getSuggestedQuestions().then(setSuggestedQuestions).catch(() => setSuggestedQuestions([]));
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isSending]);

  const submitMessage = async (message: string) => {
    const trimmed = message.trim();

    if (!trimmed || !session || isSending) {
      return;
    }

    const userMessage: ChatMessage = {
      id: crypto.randomUUID(),
      sessionId: session.id,
      role: "user",
      content: trimmed,
      createdAt: new Date().toISOString()
    };

    setMessages((current) => [...current, userMessage]);
    setInput("");
    setIsSending(true);

    try {
      const assistantMessage = await sendMessage(session.id, trimmed);
      setMessages((current) => [...current, assistantMessage]);
    } catch {
      const errorMessage: ChatMessage = {
        id: crypto.randomUUID(),
        sessionId: session.id,
        role: "assistant",
        content:
          "일시적으로 답변을 받지 못했습니다. 네트워크 상태를 확인한 뒤 잠시 후 다시 시도해 주세요.",
        createdAt: new Date().toISOString()
      };
      setMessages((current) => [...current, errorMessage]);
    } finally {
      setIsSending(false);
    }
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    void submitMessage(input);
  };

  const handleNewSession = () => {
    void startNewSession().then((nextSession) => {
      setSession(nextSession);
      setMessages([createWelcomeMessage(nextSession.id)]);
      setInput("");
    });
  };

  return (
    <main className="app-shell">
      <div className="flex h-full w-full overflow-hidden bg-[#fbfcfc]">
        <aside
          className={`flex h-full shrink-0 flex-col border-r border-clinical-line bg-[#f4f7f6] transition-[width] duration-200 ${
            isSidebarCollapsed ? "w-16" : "w-[280px]"
          } max-[720px]:w-16`}
        >
          {isSidebarCollapsed ? (
            <div className="flex h-16 items-center justify-center border-b border-clinical-line px-2">
              <button
                className="focus-ring flex h-9 w-9 shrink-0 items-center justify-center rounded-lg text-clinical-muted transition hover:bg-white hover:text-clinical-ink max-[720px]:hidden"
                type="button"
                onClick={() => setIsSidebarCollapsed(false)}
                aria-label="사이드바 펼치기"
                title="사이드바 펼치기"
              >
                <PanelLeftOpen size={19} aria-hidden />
              </button>
            </div>
          ) : (
            <div className="relative flex h-24 items-center border-b border-clinical-line px-4 max-[720px]:h-16">
              <div className="flex min-w-0 flex-col items-start gap-2 max-[720px]:hidden">
                <span className="whitespace-nowrap text-base font-bold text-clinical-ink">
                  {CHATBOT_NAME}
                </span>
                <HospitalBrand />
              </div>
              <button
                className="focus-ring absolute right-3 top-3 hidden h-9 w-9 shrink-0 items-center justify-center rounded-lg text-clinical-muted transition hover:bg-white hover:text-clinical-ink min-[721px]:flex"
                type="button"
                onClick={() => setIsSidebarCollapsed(true)}
                aria-label="사이드바 접기"
                title="사이드바 접기"
              >
                <PanelLeftClose size={19} aria-hidden />
              </button>
            </div>
          )}

          <nav className="flex-1 overflow-y-auto p-3">
            <button
              className={`focus-ring flex w-full items-center gap-3 rounded-lg px-3 py-3 text-sm font-semibold transition ${
                isSidebarCollapsed
                  ? "justify-center bg-white text-clinical-ink"
                  : "bg-clinical-teal text-white shadow-lift hover:bg-clinical-tealDark"
              } max-[720px]:justify-center max-[720px]:bg-white max-[720px]:text-clinical-ink max-[720px]:shadow-none max-[720px]:hover:bg-white`}
              type="button"
              onClick={handleNewSession}
              aria-label="새 상담 시작"
              title="새 상담 시작"
            >
              <Plus size={19} aria-hidden />
              <span className={`${isSidebarCollapsed ? "hidden" : "inline"} max-[720px]:hidden`}>
                새 상담 시작
              </span>
            </button>
          </nav>

          <div className="border-t border-clinical-line p-3">
            <Link
              className="focus-ring flex items-center gap-3 rounded-lg px-3 py-3 text-sm font-semibold text-clinical-ink transition hover:bg-white max-[720px]:justify-center"
              href="/admin"
              aria-label="관리자 화면"
              title="관리자 화면"
            >
              <LayoutDashboard size={19} aria-hidden />
              <span className={`${isSidebarCollapsed ? "hidden" : "inline"} max-[720px]:hidden`}>
                관리자 화면
              </span>
            </Link>
          </div>

        </aside>

        <section className="flex min-w-0 flex-1 flex-col bg-[#fbfcfc]">
          <header className="flex items-center justify-between gap-4 border-b border-clinical-line bg-white px-8 py-5 max-[720px]:px-4">
            <div>
              <p className="text-sm font-semibold text-clinical-teal">파킨슨 입원·한의학 안내</p>
              <h1 className="mt-1 text-2xl font-bold text-clinical-ink">{CHATBOT_NAME}</h1>
            </div>
            <div className="hidden items-center gap-2 rounded-lg border border-clinical-line bg-clinical-wash px-3 py-2 text-xs font-medium text-clinical-muted md:flex">
              <Bot size={15} className="text-clinical-teal" aria-hidden />
              한방in
            </div>
          </header>

          <div className="scrollbar-thin flex-1 overflow-y-auto px-8 py-8 max-[720px]:px-4">
            <div className="mx-auto flex min-h-full max-w-3xl flex-col gap-5">
              {showStarter ? (
                <section className="flex flex-1 flex-col justify-center pb-6">
                  <div className="mb-7">
                    <p className="text-sm font-semibold text-clinical-teal">추천 질문</p>
                    <h2 className="mt-2 text-3xl font-bold tracking-normal text-clinical-ink">
                      무엇을 안내해드릴까요?
                    </h2>
                    <p className="mt-3 max-w-2xl text-sm leading-6 text-clinical-muted">
                      진단이나 처방이 아닌 병원 행정, 한의학 일반 정보, 내원 상담 안내를 위한 화면입니다.
                    </p>
                  </div>
                  <div className="grid grid-cols-2 gap-3 max-[720px]:grid-cols-1">
                    {suggestedQuestions.map((question) => (
                      <button
                        className="focus-ring rounded-xl border border-clinical-line bg-white px-4 py-4 text-left text-sm font-semibold leading-6 text-clinical-ink shadow-sm transition hover:border-clinical-teal hover:bg-clinical-mint"
                        key={question}
                        type="button"
                        onClick={() => void submitMessage(question)}
                      >
                        <span className="mb-2 inline-flex h-8 w-8 items-center justify-center rounded-lg bg-clinical-mint text-clinical-teal">
                          <Sparkles size={16} aria-hidden />
                        </span>
                        <span className="block">{question}</span>
                      </button>
                    ))}
                  </div>
                </section>
              ) : null}

              {messages.map((message) => (
                <MessageBubble key={message.id} message={message} />
              ))}

              {isSending ? (
                <div className="flex items-center gap-3 text-sm text-clinical-muted">
                  <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-clinical-line bg-white">
                    <MessageSquareText size={17} className="text-clinical-teal" aria-hidden />
                  </div>
                  답변 생성 중
                </div>
              ) : null}
              <div ref={messagesEndRef} />
            </div>
          </div>

          <div className="border-t border-clinical-line bg-white px-8 py-5 max-[720px]:px-4">
            <form
              className="mx-auto flex max-w-3xl items-end gap-3 rounded-xl border border-clinical-line bg-white p-2 shadow-lift"
              onSubmit={handleSubmit}
            >
              <textarea
                className="max-h-40 min-h-12 flex-1 resize-none rounded-lg border-0 px-3 py-3 text-sm leading-6 text-clinical-ink outline-none placeholder:text-clinical-muted"
                value={input}
                onChange={(event) => setInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void submitMessage(input);
                  }
                }}
                placeholder="문의 내용을 입력하세요"
                aria-label="문의 내용"
                rows={1}
              />
              <button
                className="focus-ring flex h-11 w-11 shrink-0 items-center justify-center rounded-lg bg-clinical-ink text-white transition hover:bg-clinical-teal disabled:cursor-not-allowed disabled:bg-slate-300"
                type="submit"
                disabled={!input.trim() || isSending}
                aria-label="메시지 보내기"
                title="메시지 보내기"
              >
                <ArrowUp size={19} aria-hidden />
              </button>
            </form>
          </div>
        </section>
      </div>
    </main>
  );
}

function MessageBubble({ message }: { message: ChatMessage }) {
  const isUser = message.role === "user";
  const contacts = !isUser ? message.structuredContent?.contacts ?? [] : [];

  return (
    <article className={`flex ${isUser ? "justify-end" : "justify-start"}`}>
      <div
        className={`max-w-[78%] rounded-2xl px-5 py-4 text-sm leading-6 shadow-sm max-[720px]:max-w-[92%] ${
          isUser
            ? "rounded-br-md bg-clinical-teal text-white"
            : "rounded-bl-md border border-clinical-line bg-white text-clinical-ink"
        }`}
      >
        <p className="whitespace-pre-wrap">{message.content}</p>
        {contacts.length ? <ContactList contacts={contacts} /> : null}
        <time
          className={`mt-3 block text-xs ${
            isUser ? "text-white/72" : "text-clinical-muted"
          }`}
          dateTime={message.createdAt}
        >
          {new Intl.DateTimeFormat("ko-KR", {
            hour: "2-digit",
            minute: "2-digit"
          }).format(new Date(message.createdAt))}
        </time>
      </div>
    </article>
  );
}

function ContactList({ contacts }: { contacts: ChatContact[] }) {
  return (
    <div className="mt-4 border-t border-clinical-line pt-4">
      <div className="flex flex-col gap-3">
        {contacts.map((contact) => (
          <div className="flex flex-col gap-2" key={`${contact.department}-${contact.purpose}-${contact.phone ?? ""}`}>
            <div className="flex items-start gap-2">
              <Building2 size={16} className="mt-0.5 shrink-0 text-clinical-teal" aria-hidden />
              <div className="min-w-0">
                <p className="text-xs font-semibold text-clinical-muted">담당 부서</p>
                <p className="break-words text-sm font-semibold text-clinical-ink">{contact.department}</p>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2 pl-6">
              <span className="text-sm font-medium text-clinical-ink">{contact.purpose}</span>
              {contact.availableHours ? (
                <span className="inline-flex items-center gap-1 text-xs text-clinical-muted">
                  <Clock3 size={13} aria-hidden />
                  {contact.availableHours}
                </span>
              ) : null}
            </div>
            {contact.phone ? (
              <a
                className="focus-ring ml-6 inline-flex min-h-10 w-fit items-center gap-2 rounded-lg bg-clinical-teal px-3 py-2 text-sm font-semibold text-white transition hover:bg-clinical-tealDark"
                href={`tel:${contact.phone.replace(/[^\d+]/g, "")}`}
                aria-label={`${contact.purpose} 전화 걸기 ${contact.phone}`}
              >
                <PhoneCall size={16} aria-hidden />
                <span>전화 걸기</span>
                <span className="font-mono text-xs">{contact.phone}</span>
              </a>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  );
}
