# Research Assistant With Memory — Frontend (Stage 2)

Next.js (App Router) + TypeScript + Tailwind CSS frontend for the **Research Assistant With Memory** academic workspace.

## Phase 9A Status
- Application shell (collapsible desktop sidebar, mobile navigation drawer, persistent top header)
- Academic Research Workspace design tokens (`#FFFFFF`, `#F8F7F4`, `#F5F4F0`, `#536B5B`, `#E6EFE7`, `#F8E6E5`, `#E8EFF5`)
- Dashboard foundation (`/`) and route scaffolds for all workspace, personal, and management pages

## Local Development

```powershell
cd frontend
copy .env.example .env.local
npm install
npm run dev
```

Open http://localhost:3000 (backend API expected at `http://127.0.0.1:8000`).

## Verification Commands

```powershell
npx tsc --noEmit
npm run lint
npm run build
```
