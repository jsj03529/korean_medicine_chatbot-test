import { expect, test } from "@playwright/test";

const sessionId = "00000000-0000-0000-0000-000000000001";

test.beforeEach(async ({ page }) => {
  await page.route("**/api/chat/suggested-questions", async (route) => {
    await route.fulfill({ json: { questions: ["입원 준비물은 무엇인가요?"] } });
  });
});

test("sends consecutive questions, shows loading, and exposes no source markers", async ({ page }) => {
  let responseIndex = 0;
  const answers = [
    "파킨슨 입원 프로그램에는 운동치료와 식이 교육 등이 포함될 수 있습니다.",
    "비용은 입원 기간과 치료 구성에 따라 달라 병원에 확인해야 합니다."
  ];
  await page.route("**/api/chat/messages", async (route) => {
    const content = answers[responseIndex++];
    await new Promise((resolve) => setTimeout(resolve, 250));
    await route.fulfill({
      json: {
        message: {
          id: crypto.randomUUID(),
          sessionId,
          role: "assistant",
          content,
          createdAt: new Date().toISOString()
        }
      }
    });
  });
  await page.goto("/");
  await expect(page.getByText(/병원 공개 안내와 준비된 근거 자료/)).toBeVisible();

  const input = page.getByLabel("문의 내용");
  await input.fill("파킨슨 입원 프로그램 뭐 해?");
  await page.getByRole("button", { name: "메시지 보내기" }).click();
  await expect(page.getByText("답변 생성 중")).toBeVisible();
  await expect(page.getByText(answers[0])).toBeVisible();

  await input.fill("그 비용은요?");
  await page.getByRole("button", { name: "메시지 보내기" }).click();
  await expect(page.getByText(answers[1])).toBeVisible();
  await expect(page.locator("main")).not.toContainText(/\[\d+(?:\s*,\s*\d+)*\]/);
});

test("shows a patient-facing assistant error after a network failure", async ({ page }) => {
  await page.route("**/api/chat/messages", (route) => route.abort("failed"));
  await page.goto("/");
  await expect(page.getByText(/병원 공개 안내와 준비된 근거 자료/)).toBeVisible();

  await page.getByLabel("문의 내용").fill("입원 절차 알려줘");
  await page.getByRole("button", { name: "메시지 보내기" }).click();

  await expect(
    page.getByText("일시적으로 답변을 받지 못했습니다. 네트워크 상태를 확인한 뒤 잠시 후 다시 시도해 주세요.")
  ).toBeVisible();
  await expect(page.getByLabel("문의 내용")).toBeEnabled();
});
