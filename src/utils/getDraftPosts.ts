import type { CollectionEntry } from "astro:content";
import { getRelativeLocaleUrl } from "astro:i18n";
import { getPostSlug } from "./getPostPaths";
import config from "@/config";

/**
 * Returns posts marked `draft: true`, most recently touched first.
 *
 * `postFilter()` drops these from every public listing, so the `/drafts` area
 * is the only place they appear. Returns nothing when the feature is off, so
 * disabling it keeps draft pages out of the build entirely.
 */
export function getDraftPosts(posts: CollectionEntry<"posts">[]) {
  if (!config.features.drafts) return [];

  return posts
    .filter(({ data }) => data.draft === true)
    .sort(
      (a, b) =>
        new Date(b.data.modDatetime ?? b.data.pubDatetime).getTime() -
        new Date(a.data.modDatetime ?? a.data.pubDatetime).getTime()
    );
}

/**
 * Returns a navigable URL for a draft preview, mirroring `getPostUrl()`.
 * e.g. `/drafts/my-post`
 */
export function getDraftUrl(
  id: string,
  filePath: string | undefined,
  locale: string | undefined = config.site.lang
): string {
  // getPostSlug() already returns a leading slash.
  return getRelativeLocaleUrl(locale, `drafts${getPostSlug(id, filePath)}`);
}
