"use client";

import {
  CheckCircle2,
  FileText,
  House,
  MessageSquareWarning,
  PanelLeftClose,
  PanelLeftOpen,
  PanelRight,
  Save,
  Search
} from "lucide-react";
import Link from "next/link";
import { useEffect, useMemo, useState } from "react";
import { HospitalBrand } from "@/components/HospitalBrand";
import { CHATBOT_NAME } from "@/lib/branding";
import {
  getQuestionCategories,
  getReviewStatuses,
  getUnansweredQuestions,
  publishAnswer
} from "@/services/admin-service";
import type {
  QuestionCategory,
  ReviewStatus,
  UnansweredQuestion
} from "@/types/chat";

const categoryLabels: Record<QuestionCategory | "all", string> = {
  all: "전체 카테고리",
  hospital: "병원 행정",
  kanpo: "한의학",
  parkinson: "파킨슨",
  other: "기타"
};

const statusLabels: Record<ReviewStatus | "all", string> = {
  all: "전체 상태",
  new: "신규",
  draft: "답변 작성 중",
  approved: "승인",
  on_hold: "보류",
  rejected: "반려"
};

export function AdminDashboard() {
  const [questions, setQuestions] = useState<UnansweredQuestion[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [category, setCategory] = useState<QuestionCategory | "all">("all");
  const [status, setStatus] = useState<ReviewStatus | "all">("all");
  const [query, setQuery] = useState("");
  const [draftAnswer, setDraftAnswer] = useState("");
  const [generalizedQuestion, setGeneralizedQuestion] = useState("");
  const [alternativeQuestions, setAlternativeQuestions] = useState("");
  const [isPublishing, setIsPublishing] = useState(false);
  const [publishError, setPublishError] = useState("");
  const [isSidebarCollapsed, setIsSidebarCollapsed] = useState(false);
  const [loadError, setLoadError] = useState("");

  useEffect(() => {
    void getUnansweredQuestions()
      .then((nextQuestions) => {
        setQuestions(nextQuestions);
        setSelectedId(nextQuestions[0]?.id ?? "");
        setDraftAnswer(nextQuestions[0]?.expertAnswer ?? "");
        setGeneralizedQuestion(nextQuestions[0]?.question ?? "");
        setLoadError("");
      })
      .catch((error) => {
        setQuestions([]);
        setSelectedId("");
        setDraftAnswer("");
        setLoadError(error instanceof Error ? error.message : "검토 목록을 불러오지 못했습니다.");
      });
  }, []);

  const selectedQuestion = questions.find((question) => question.id === selectedId) ?? questions[0];

  const filteredQuestions = useMemo(() => {
    return questions.filter((question) => {
      const matchesCategory = category === "all" || question.category === category;
      const matchesStatus = status === "all" || question.status === status;
      const matchesQuery =
        !query.trim() ||
        question.question.toLowerCase().includes(query.trim().toLowerCase()) ||
        question.sessionId.toLowerCase().includes(query.trim().toLowerCase());

      return matchesCategory && matchesStatus && matchesQuery;
    });
  }, [category, query, questions, status]);

  const handleSelectQuestion = (question: UnansweredQuestion) => {
    setSelectedId(question.id);
    setDraftAnswer(question.expertAnswer ?? "");
    setGeneralizedQuestion(question.question);
    setAlternativeQuestions("");
    setPublishError("");
  };

  const patchQuestion = (nextQuestion: UnansweredQuestion) => {
    setQuestions((current) =>
      current.map((question) => (question.id === nextQuestion.id ? nextQuestion : question))
    );
  };

  const handlePublishAnswer = async () => {
    if (!selectedQuestion) {
      return;
    }

    setIsPublishing(true);
    setPublishError("");
    try {
      const nextQuestion = await publishAnswer(
        selectedQuestion,
        generalizedQuestion,
        draftAnswer,
        alternativeQuestions.split("\n").map((item) => item.trim()).filter(Boolean)
      );
      patchQuestion(nextQuestion);
      setSelectedId(nextQuestion.id);
    } catch (error) {
      setPublishError(error instanceof Error ? error.message : "답변을 게시하지 못했습니다.");
    } finally {
      setIsPublishing(false);
    }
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

          <nav className="border-b border-clinical-line p-3">
            <Link
              className="focus-ring flex items-center gap-3 rounded-lg px-3 py-3 text-sm font-semibold text-clinical-ink transition hover:bg-white max-[720px]:justify-center"
              href="/"
              aria-label="환자 화면"
              title="환자 화면"
            >
              <House size={19} aria-hidden />
              <span className={`${isSidebarCollapsed ? "hidden" : "inline"} max-[720px]:hidden`}>
                환자 화면
              </span>
            </Link>
          </nav>

          <div className="flex min-h-0 flex-1 flex-col">
            <div
              className={`space-y-3 border-b border-clinical-line p-4 ${
                isSidebarCollapsed ? "hidden" : ""
              } max-[720px]:hidden`}
            >
              <label className="flex items-center gap-2 rounded-lg border border-clinical-line bg-white px-3 py-2">
                <Search size={17} className="text-clinical-muted" aria-hidden />
                <input
                  className="min-w-0 flex-1 border-0 bg-transparent text-sm text-clinical-ink outline-none placeholder:text-clinical-muted"
                  value={query}
                  onChange={(event) => setQuery(event.target.value)}
                  placeholder="질문 또는 세션 검색"
                  aria-label="질문 또는 세션 검색"
                />
              </label>

              <div className="grid grid-cols-2 gap-3">
                <select
                  className="focus-ring rounded-lg border border-clinical-line bg-white px-3 py-2 text-sm text-clinical-ink"
                  value={category}
                  onChange={(event) => setCategory(event.target.value as QuestionCategory | "all")}
                  aria-label="카테고리 필터"
                >
                  {getQuestionCategories().map((item) => (
                    <option key={item} value={item}>
                      {categoryLabels[item]}
                    </option>
                  ))}
                </select>
                <select
                  className="focus-ring rounded-lg border border-clinical-line bg-white px-3 py-2 text-sm text-clinical-ink"
                  value={status}
                  onChange={(event) => setStatus(event.target.value as ReviewStatus | "all")}
                  aria-label="상태 필터"
                >
                  {getReviewStatuses().map((item) => (
                    <option key={item} value={item}>
                      {statusLabels[item]}
                    </option>
                  ))}
                </select>
              </div>
            </div>
          </div>
        </aside>

        <section className="flex min-w-0 flex-1 flex-col">
          <header className="flex h-16 items-center justify-between gap-5 border-b border-clinical-line bg-white px-7 max-[760px]:px-4">
            <div>
              <p className="text-sm font-semibold text-clinical-teal">관리자 화면</p>
              <h1 className="text-xl font-bold text-clinical-ink">미답변 질문 관리</h1>
            </div>
            <div className="hidden rounded-lg border border-clinical-line bg-clinical-wash px-3 py-2 text-xs font-medium text-clinical-muted md:block">
              검토 대상 질문
            </div>
          </header>

          <div className="grid min-h-0 flex-1 grid-cols-[440px_minmax(0,1fr)] max-[1050px]:grid-cols-1">
            <div className="flex min-h-0 flex-col border-r border-clinical-line bg-[#f7faf9] max-[1050px]:border-b max-[1050px]:border-r-0">
              <div className="hidden space-y-3 border-b border-clinical-line p-4 max-[720px]:block">
                <label className="flex items-center gap-2 rounded-lg border border-clinical-line bg-white px-3 py-2">
                  <Search size={17} className="text-clinical-muted" aria-hidden />
                  <input
                    className="min-w-0 flex-1 border-0 bg-transparent text-sm text-clinical-ink outline-none placeholder:text-clinical-muted"
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    placeholder="질문 또는 세션 검색"
                    aria-label="질문 또는 세션 검색"
                  />
                </label>
              </div>

              <div className="scrollbar-thin min-h-0 flex-1 overflow-y-auto p-4">
              <div className="mb-3 flex items-center justify-between text-sm">
                <span className="font-semibold text-clinical-ink">검토 대기 목록</span>
                <span className="text-clinical-muted">{filteredQuestions.length}건</span>
              </div>
              {loadError ? (
                <div className="mb-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-sm text-rose-700">
                  {loadError}
                </div>
              ) : null}
              <div className="space-y-3">
                {filteredQuestions.map((question) => {
                  const isSelected = selectedQuestion?.id === question.id;

                  return (
                    <button
                      className={`focus-ring w-full rounded-xl border bg-white p-4 text-left transition ${
                        isSelected
                          ? "border-clinical-teal shadow-lift"
                          : "border-clinical-line hover:border-clinical-teal"
                      }`}
                      key={question.id}
                      type="button"
                      onClick={() => handleSelectQuestion(question)}
                    >
                      <div className="flex items-center justify-between gap-3">
                        <StatusBadge status={question.status} />
                        <span className="font-mono text-xs text-clinical-muted">
                          {question.id}
                        </span>
                      </div>
                      <p className="mt-3 line-clamp-2 text-sm font-semibold leading-6 text-clinical-ink">
                        {question.question}
                      </p>
                      <div className="mt-4 flex items-center justify-between text-xs text-clinical-muted">
                        <span>{categoryLabels[question.category]}</span>
                        <time dateTime={question.createdAt}>
                          {new Intl.DateTimeFormat("ko-KR", {
                            month: "2-digit",
                            day: "2-digit",
                            hour: "2-digit",
                            minute: "2-digit"
                          }).format(new Date(question.createdAt))}
                        </time>
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          <section className="scrollbar-thin min-h-0 overflow-y-auto bg-[#fbfcfc] p-7 max-[760px]:p-4">
            {selectedQuestion ? (
              <div className="max-w-5xl">
                <div className="mb-5 flex items-start justify-between gap-5">
                  <div>
                    <div className="flex items-center gap-2 text-sm font-semibold text-clinical-teal">
                      <PanelRight size={17} aria-hidden />
                      질문 상세
                    </div>
                    <h2 className="mt-2 text-2xl font-bold leading-9 text-clinical-ink">
                      {selectedQuestion.question}
                    </h2>
                  </div>
                  <StatusBadge status={selectedQuestion.status} />
                </div>

                <div className="grid grid-cols-3 gap-3 max-[760px]:grid-cols-1">
                  <InfoBlock label="카테고리" value={categoryLabels[selectedQuestion.category]} />
                  <InfoBlock label="세션" value={selectedQuestion.sessionId} mono />
                  <InfoBlock
                    label="등록 시각"
                    value={new Intl.DateTimeFormat("ko-KR", {
                      dateStyle: "medium",
                      timeStyle: "short"
                    }).format(new Date(selectedQuestion.createdAt))}
                  />
                </div>

                <div className="mt-5 grid grid-cols-2 gap-4 max-[900px]:grid-cols-1">
                  <section className="rounded-xl border border-clinical-line bg-white p-5">
                    <div className="mb-3 flex items-center gap-2 text-sm font-bold text-clinical-ink">
                      <MessageSquareWarning size={17} className="text-clinical-amber" aria-hidden />
                      백엔드 판정 메모
                    </div>
                    <p className="text-sm leading-6 text-clinical-muted">
                      {selectedQuestion.backendReason}
                    </p>
                    <p className="mt-4 text-xs leading-5 text-clinical-muted">
                      챗봇이 충분히 답하지 못한 이유와 당시 검색 결과를 바탕으로 등록된 질문입니다.
                    </p>
                  </section>

                  <section className="rounded-xl border border-clinical-line bg-white p-5">
                    <div className="mb-3 flex items-center gap-2 text-sm font-bold text-clinical-ink">
                      <FileText size={17} className="text-clinical-teal" aria-hidden />
                      사용자 맥락
                    </div>
                    <p className="text-sm leading-6 text-clinical-muted">
                      {selectedQuestion.patientContext}
                    </p>
                  </section>
                </div>

                <section className="mt-5 rounded-xl border border-clinical-line bg-white p-5">
                  <div className="flex items-start justify-between gap-4">
                    <div>
                      <h3 className="text-sm font-bold text-clinical-ink">모범답안 게시</h3>
                      <p className="mt-1 text-xs leading-5 text-clinical-muted">
                        저장이 완료되면 다음 질문부터 바로 검색에 사용됩니다.
                      </p>
                    </div>
                    <StatusBadge status={selectedQuestion.status} />
                  </div>

                  <label className="mt-4 block text-xs font-semibold text-clinical-muted">
                    일반화한 질문
                    <input
                      className="focus-ring mt-2 w-full rounded-lg border border-clinical-line bg-[#fbfcfc] px-4 py-3 text-sm text-clinical-ink"
                      value={generalizedQuestion}
                      onChange={(event) => setGeneralizedQuestion(event.target.value)}
                      placeholder="여러 사용자에게 적용할 수 있는 질문"
                    />
                  </label>

                  <label className="mt-4 block text-xs font-semibold text-clinical-muted">
                    유사 질문
                    <textarea
                      className="focus-ring mt-2 min-h-24 w-full resize-y rounded-lg border border-clinical-line bg-[#fbfcfc] px-4 py-3 text-sm leading-6 text-clinical-ink"
                      value={alternativeQuestions}
                      onChange={(event) => setAlternativeQuestions(event.target.value)}
                      placeholder="한 줄에 하나씩 입력"
                    />
                  </label>

                  <textarea
                    className="focus-ring mt-4 min-h-48 w-full resize-y rounded-xl border border-clinical-line bg-[#fbfcfc] p-4 text-sm leading-6 text-clinical-ink placeholder:text-clinical-muted"
                    value={draftAnswer}
                    onChange={(event) => setDraftAnswer(event.target.value)}
                    placeholder="환자에게 바로 보여줄 답변을 입력하세요"
                    aria-label="전문가 답변"
                  />

                  {publishError ? (
                    <p className="mt-3 text-sm text-rose-700">{publishError}</p>
                  ) : null}

                  <div className="mt-4 flex items-center justify-between gap-4">
                    <p className="text-xs text-clinical-muted">
                      {selectedQuestion.updatedAt
                        ? `마지막 수정: ${new Intl.DateTimeFormat("ko-KR", {
                            dateStyle: "medium",
                            timeStyle: "short"
                          }).format(new Date(selectedQuestion.updatedAt))}`
                        : "아직 저장된 수정 사항이 없습니다."}
                    </p>
                    <button
                      className="focus-ring inline-flex items-center gap-2 rounded-lg bg-clinical-teal px-4 py-2.5 text-sm font-semibold text-white shadow-lift transition hover:bg-clinical-tealDark"
                      type="button"
                      onClick={() => void handlePublishAnswer()}
                      disabled={!generalizedQuestion.trim() || !draftAnswer.trim() || isPublishing}
                    >
                      <Save size={17} aria-hidden />
                      {isPublishing ? "게시 중" : "답변 저장 후 사용 시작"}
                    </button>
                  </div>
                </section>
              </div>
            ) : (
              <div className="flex min-h-[420px] items-center justify-center rounded-xl border border-dashed border-clinical-line bg-white text-clinical-muted">
                선택할 질문이 없습니다.
              </div>
            )}
          </section>
          </div>
        </section>
      </div>
    </main>
  );
}

function StatusBadge({ status }: { status: ReviewStatus }) {
  const tone =
    status === "approved"
      ? "border-emerald-200 bg-emerald-50 text-emerald-700"
      : status === "rejected"
        ? "border-rose-200 bg-rose-50 text-rose-700"
        : status === "on_hold"
          ? "border-amber-200 bg-amber-50 text-amber-700"
          : "border-clinical-line bg-clinical-wash text-clinical-ink";

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${tone}`}
    >
      {status === "approved" ? <CheckCircle2 size={13} aria-hidden /> : null}
      {statusLabels[status]}
    </span>
  );
}

function InfoBlock({
  label,
  value,
  mono = false
}: {
  label: string;
  value: string;
  mono?: boolean;
}) {
  return (
    <div className="rounded-xl border border-clinical-line bg-white p-4">
      <p className="text-xs font-semibold text-clinical-muted">{label}</p>
      <p
        className={`mt-2 truncate text-sm font-semibold text-clinical-ink ${
          mono ? "font-mono" : ""
        }`}
        title={value}
      >
        {value}
      </p>
    </div>
  );
}
