export type ChatRole = "assistant" | "user";

export type ChatMessage = {
  id: string;
  sessionId: string;
  role: ChatRole;
  content: string;
  createdAt: string;
};

export type ChatSession = {
  id: string;
  startedAt: string;
};

export type QuestionCategory = "hospital" | "kanpo" | "parkinson" | "other";

export type ReviewStatus = "new" | "draft" | "approved" | "on_hold" | "rejected";

export type UnansweredQuestion = {
  id: string;
  sessionId: string;
  question: string;
  category: QuestionCategory;
  status: ReviewStatus;
  createdAt: string;
  patientContext: string;
  backendReason: string;
  expertAnswer?: string;
  updatedAt?: string;
};
