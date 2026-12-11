"use client";

import { useMemo } from "react";
import { useAuth } from "@/components/auth/AuthProvider";
import { createApiClient } from "@/lib/api/endpoints";

export function useApiClient() {
  const { accessToken, signOut } = useAuth();

  return useMemo(
    () =>
      createApiClient(accessToken, () => {
        void signOut();
      }),
    [accessToken, signOut]
  );
}
