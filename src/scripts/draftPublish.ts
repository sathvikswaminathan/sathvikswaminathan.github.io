/**
 * Publishing a draft from the browser.
 *
 * Reads the post's markdown through the GitHub Contents API, rewrites its
 * frontmatter so the post goes live dated today, and commits it back. The push
 * triggers the normal Pages deploy, so the post appears on the site a minute or
 * two later.
 */

import { GITHUB_API, githubHeaders } from "./githubAuth";

/** Frontmatter block at the very start of the file, and the body after it. */
const FRONTMATTER = /^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/;

/** Matches a top-level key, ignoring nested list items and mapping values. */
const topLevelKey = (key: string) => new RegExp(`^${key}[ \\t]*:`);

/** `2026-12-26T18:04:12Z` — ISO 8601 without milliseconds, to match existing posts. */
export function publishTimestamp(now: Date = new Date()): string {
  return now.toISOString().replace(/\.\d{3}Z$/, "Z");
}

/**
 * Rewrites draft frontmatter for publication:
 *
 * - `pubDatetime` becomes the moment of publishing, so the post is dated the
 *   day it goes public rather than the day it was started
 * - `draft` is dropped, which is what moves it out of /drafts and into the site
 * - `modDatetime` is dropped too, otherwise listings would show "Updated" on a
 *   post nobody has seen before
 *
 * Other keys keep their original order and formatting.
 */
export function stampPublished(source: string, isoNow: string): string {
  const match = source.match(FRONTMATTER);
  if (!match) {
    throw new Error("the file has no frontmatter block");
  }

  const body = source.slice(match[0].length);
  const lines = match[1]
    .split(/\r?\n/)
    .filter(
      line =>
        !topLevelKey("draft").test(line) &&
        !topLevelKey("modDatetime").test(line)
    );

  const pubIndex = lines.findIndex(line =>
    topLevelKey("pubDatetime").test(line)
  );
  if (pubIndex === -1) {
    lines.unshift(`pubDatetime: ${isoNow}`);
  } else {
    lines[pubIndex] = `pubDatetime: ${isoNow}`;
  }

  return `---\n${lines.join("\n")}\n---\n${body}`;
}

/**
 * btoa/atob only handle latin-1, so round-trip through UTF-8 bytes. Posts are
 * full of ×, →, — and Greek letters; passing those to btoa directly throws.
 *
 * Exported so the round-trip can be covered by tests.
 */
export function encodeBase64(text: string): string {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const byte of bytes) binary += String.fromCharCode(byte);
  return btoa(binary);
}

export function decodeBase64(base64: string): string {
  const binary = atob(base64.replace(/\s/g, ""));
  const bytes = Uint8Array.from(binary, char => char.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

/** Each segment encoded separately so the slashes survive. */
function encodePath(path: string): string {
  return path.split("/").map(encodeURIComponent).join("/");
}

async function errorMessage(response: Response): Promise<string> {
  const body = (await response.json().catch(() => null)) as {
    message?: string;
  } | null;
  return body?.message ?? `GitHub returned ${response.status}.`;
}

type PublishOptions = {
  token: string;
  /** "owner/name" */
  repo: string;
  branch: string;
  /** Repo-relative path, e.g. "src/content/posts/my-post.md" */
  path: string;
  title: string;
};

/** Commits the draft as a published post. Resolves to the new commit SHA. */
export async function publishDraft({
  token,
  repo,
  branch,
  path,
  title,
}: PublishOptions): Promise<string> {
  const headers = githubHeaders(token);
  const endpoint = `${GITHUB_API}/repos/${repo}/contents/${encodePath(path)}`;

  const existing = await fetch(
    `${endpoint}?ref=${encodeURIComponent(branch)}`,
    { headers }
  );
  if (!existing.ok) {
    throw new Error(`couldn't read ${path} — ${await errorMessage(existing)}`);
  }

  const file = (await existing.json()) as { content?: string; sha?: string };
  if (!file.content || !file.sha) {
    throw new Error(`${path} didn't come back as a file`);
  }

  const updated = stampPublished(
    decodeBase64(file.content),
    publishTimestamp()
  );

  // `sha` makes this a compare-and-swap: if the file changed since the read,
  // GitHub rejects the write instead of clobbering it.
  const committed = await fetch(endpoint, {
    method: "PUT",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify({
      message: `Publish '${title}'`,
      content: encodeBase64(updated),
      sha: file.sha,
      branch,
    }),
  });
  if (!committed.ok) {
    throw new Error(await errorMessage(committed));
  }

  const result = (await committed.json()) as { commit?: { sha?: string } };
  return result.commit?.sha ?? "";
}
