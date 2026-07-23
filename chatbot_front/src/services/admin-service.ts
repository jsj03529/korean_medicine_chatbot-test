import type {
  QuestionCategory,
  ReviewStatus,
  UnansweredQuestion
} from "@/types/chat";
import { apiFetch } from "@/lib/api-client";
import { getSupabaseAccessToken } from "@/lib/supabase-client";

async function adminHeaders(): Promise<Record<string, string>> {
  const token = await getSupabaseAccessToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

export async function getUnansweredQuestions() {
  const response = await apiFetch<{ questions: UnansweredQuestion[] }>(
    "/api/admin/unanswered-questions",
    { headers: await adminHeaders() }
  );
  return response.questions;
}

export function getQuestionCategories(): Array<"all" | QuestionCategory> {
  return ["all", "hospital", "kanpo", "parkinson", "other"];
}

export function getReviewStatuses(): Array<"all" | ReviewStatus> {
  return ["all", "new", "draft", "approved", "on_hold", "rejected"];
}

export async function saveExpertAnswer(
  question: UnansweredQuestion,
  expertAnswer: string
): Promise<UnansweredQuestion> {
  const response = await apiFetch<{ question: UnansweredQuestion }>(
    `/api/admin/unanswered-questions/${question.id}/expert-answer`,
    {
      method: "PATCH",
      headers: await adminHeaders(),
      body: JSON.stringify({ expertAnswer })
    }
  );
  return response.question;
}

export async function updateReviewStatus(
  question: UnansweredQuestion,
  status: ReviewStatus
): Promise<UnansweredQuestion> {
  const response = await apiFetch<{ question: UnansweredQuestion }>(
    `/api/admin/unanswered-questions/${question.id}/status`,
    {
      method: "PATCH",
      headers: await adminHeaders(),
      body: JSON.stringify({ status })
    }
  );
  return response.question;
}

export async function publishAnswer(
  question: UnansweredQuestion,
  generalizedQuestion: string,
  answer: string,
  alternativeQuestions: string[]
): Promise<UnansweredQuestion> {
  const response = await apiFetch<{ question: UnansweredQuestion }>(
    `/api/admin/unanswered-questions/${question.id}/publish`,
    {
      method: "POST",
      headers: await adminHeaders(),
      body: JSON.stringify({ generalizedQuestion, answer, alternativeQuestions })
    }
  );
  return response.question;
}
