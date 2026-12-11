import { Suspense } from "react";
import { LiteratureVaultClient } from "@/components/sources/LiteratureVaultClient";

export default function LiteratureVaultPage() {
  return (
    <Suspense
      fallback={
        <div className="flex h-[50vh] items-center justify-center text-xs text-[var(--text-secondary)]">
          Loading Literature Vault...
        </div>
      }
    >
      <LiteratureVaultClient />
    </Suspense>
  );
}
