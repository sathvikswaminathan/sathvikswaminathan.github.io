import type { APIRoute } from "astro";

const getRobotsTxt = (sitemapURL: URL) => `
User-agent: *
Allow: /

Sitemap: ${sitemapURL.href}
`;

/**
 * Note: /drafts is deliberately NOT disallowed here.
 *
 * robots.txt is itself public, so listing the path would advertise it to the
 * first curious visitor — and a disallowed page can still be indexed as a
 * bare URL, because the crawler never fetches it and so never sees the
 * `noindex` tag. Letting crawlers read the pages and obey `noindex` keeps
 * drafts out of search results more reliably, and quietly.
 */
export const GET: APIRoute = ({ site }) => {
  const sitemapURL = new URL("sitemap-index.xml", site);
  return new Response(getRobotsTxt(sitemapURL));
};
