/**
 * Shows the "Drafts" nav link only once a token has been saved in this browser.
 *
 * Deliberately cheap — no GitHub call on every page load. The link is a
 * convenience for the author, and revealing it proves nothing: /drafts does its
 * own check, and the URL is guessable anyway.
 */

import { getToken } from "./githubAuth";

function syncDraftsNav() {
  const item = document.querySelector<HTMLElement>("[data-drafts-nav]");
  item?.classList.toggle("hidden", !getToken());
}

// Idempotent, so running it immediately as well as on page-load is safe and
// avoids depending on this module executing before astro:page-load fires.
syncDraftsNav();
document.addEventListener("astro:page-load", syncDraftsNav);
window.addEventListener("drafts:authchange", syncDraftsNav);
