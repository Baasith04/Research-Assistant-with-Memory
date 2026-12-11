import { Suspense } from "react";
import { AssistantClient } from "@/components/chat/AssistantClient";

export default function AssistantPage() {
  return (
    <Suspense
      fallback={
        <div className="flex h-[60vh] items-center justify-center text-xs text-[var(--text-secondary)]">
          Loading AI Research Assistant...
        </div>
      }
    >
      <AssistantClient />
    </Suspense>
  );
}
