import Image from "next/image";
import { HOSPITAL_HOME_URL } from "@/lib/branding";

type HospitalBrandProps = {
  collapsed?: boolean;
  className?: string;
};

export function HospitalBrand({ collapsed = false, className = "" }: HospitalBrandProps) {
  if (collapsed) {
    return (
      <a
        className="focus-ring flex h-10 w-10 items-center justify-center rounded-lg"
        href={HOSPITAL_HOME_URL}
        target="_blank"
        rel="noreferrer"
        aria-label="홈페이지로 이동"
      >
        <Image className="h-auto w-8" src="/logo.svg" width={32} height={8} alt="" priority />
      </a>
    );
  }

  return (
    <a
      className={`focus-ring inline-flex max-w-full items-center rounded-lg ${className}`}
      href={HOSPITAL_HOME_URL}
      target="_blank"
      rel="noreferrer"
      aria-label="홈페이지로 이동"
    >
      <Image
        className="h-auto w-[136px]"
        src="/logo.svg"
        width={136}
        height={31}
        alt="브랜딩 로고"
        priority
      />
    </a>
  );
}
