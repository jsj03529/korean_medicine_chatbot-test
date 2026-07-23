import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "챗봇 이름 미정 | 파킨슨 입원·한의학 안내",
  description: "임시 브랜딩을 사용하는 파킨슨 입원 및 한의학 안내 챗봇 프론트엔드 프로토타입입니다."
};

export default function RootLayout({
  children
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="ko">
      <body>{children}</body>
    </html>
  );
}
