/**
 * Browser-side GitHub identity check used by the `/drafts` area.
 *
 * The token is a personal access token the author pastes once; it lives in
 * localStorage and is only ever sent to api.github.com. `public_repo` scope is
 * enough — it covers both the identity call here and the commit that the
 * Publish button makes.
 *
 * This is a visibility gate, not access control: draft HTML is already on the
 * wire by the time any of this runs. See DraftsConfig in src/types/config.ts.
 */

const TOKEN_KEY = "drafts:gh-token";
const SESSION_KEY = "drafts:gh-session";

/**
 * How long a successful check is trusted before being made again. Short enough
 * that a revoked token stops working quickly, long enough that clicking through
 * several drafts doesn't hit the API on every page.
 */
const SESSION_TTL = 10 * 60 * 1000;

export const GITHUB_API = "https://api.github.com";

/** URL that opens GitHub's token form with the right scope pre-selected. */
export const CREATE_TOKEN_URL =
  "https://github.com/settings/tokens/new?scopes=public_repo&description=Blog%20drafts";

type Session = { login: string; at: number };

export type VerifyResult =
  { ok: true; login: string } | { ok: false; login?: string; reason: string };

/** Headers every GitHub REST call in the drafts area uses. */
export function githubHeaders(token: string): Record<string, string> {
  return {
    Authorization: `Bearer ${token}`,
    Accept: "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28",
  };
}

export function getToken(): string | null {
  try {
    return localStorage.getItem(TOKEN_KEY);
  } catch {
    // Private browsing modes can throw on storage access.
    return null;
  }
}

export function setToken(token: string): void {
  try {
    localStorage.setItem(TOKEN_KEY, token);
  } catch {
    /* non-fatal: the gate just won't be remembered */
  }
}

export function clearAuth(): void {
  try {
    localStorage.removeItem(TOKEN_KEY);
    sessionStorage.removeItem(SESSION_KEY);
  } catch {
    /* ignore */
  }
}

/** Returns the cached check result if it hasn't gone stale. */
export function readSession(): Session | null {
  try {
    const raw = sessionStorage.getItem(SESSION_KEY);
    if (!raw) return null;
    const session = JSON.parse(raw) as Session;
    if (typeof session?.login !== "string" || typeof session?.at !== "number") {
      return null;
    }
    return Date.now() - session.at < SESSION_TTL ? session : null;
  } catch {
    return null;
  }
}

export function writeSession(login: string): void {
  try {
    sessionStorage.setItem(
      SESSION_KEY,
      JSON.stringify({ login, at: Date.now() } satisfies Session)
    );
  } catch {
    /* ignore */
  }
}

/** Asks GitHub who owns the token. Network and HTTP errors come back as `ok: false`. */
export async function verifyToken(token: string): Promise<VerifyResult> {
  let response: Response;
  try {
    response = await fetch(`${GITHUB_API}/user`, {
      headers: githubHeaders(token),
    });
  } catch {
    return {
      ok: false,
      reason: "Couldn't reach GitHub. Check your connection.",
    };
  }

  if (response.status === 401) {
    return { ok: false, reason: "GitHub rejected that token." };
  }
  if (!response.ok) {
    return { ok: false, reason: `GitHub returned ${response.status}.` };
  }

  const body = (await response.json()) as { login?: string };
  const login = typeof body.login === "string" ? body.login : "";
  if (!login) {
    return { ok: false, reason: "GitHub didn't return an account name." };
  }
  return { ok: true, login };
}
