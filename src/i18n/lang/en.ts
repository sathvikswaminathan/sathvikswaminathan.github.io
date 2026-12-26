import type { UIStrings } from "../types";

export default {
  nav: {
    home: "Home",
    posts: "Posts",
    tags: "Tags",
    about: "About",
    archives: "Archives",
    search: "Search",
    drafts: "Drafts",
  },
  post: {
    publishedAt: "Published at",
    updatedAt: "Updated",
    sharePostIntro: "Share this post:",
    sharePostOn: "Share this post on {{platform}}",
    sharePostViaEmail: "Share this post via email",
    tagLabel: "Tags",
    backToTop: "Back to top",
    goBack: "Go back",
    editPage: "Edit page",
    previousPost: "Previous Post",
    nextPost: "Next Post",
    comments: "Comments",
  },
  pagination: {
    prev: "Prev",
    next: "Next",
    page: "Page",
  },
  home: {
    socialLinks: "Social Links",
    featured: "Featured",
    recentPosts: "Recent Posts",
    allPosts: "All Posts",
  },
  footer: {
    copyright: "Copyright",
    allRightsReserved: "All rights reserved.",
  },
  pages: {
    tagTitle: "Tag",
    tagDesc: "All the articles with the tag",

    tagsTitle: "Tags",
    tagsDesc: "All the tags used in posts.",

    postsTitle: "Posts",
    postsDesc: "All the articles I've posted.",

    archivesTitle: "Archives",
    archivesDesc: "All the articles I've archived.",

    searchTitle: "Search",
    searchDesc: "Search any article ...",

    draftsTitle: "Drafts",
    draftsDesc: "Unpublished posts. Sign in with GitHub to read them.",
  },
  drafts: {
    signInTitle: "Sign in to read drafts",
    signInIntro:
      "Drafts are hidden from the site. Paste a GitHub personal access token to confirm you're the author.",
    tokenLabel: "GitHub personal access token",
    tokenHelp:
      "Stored in this browser only, never sent anywhere except github.com. The public_repo scope is enough — it lets the Publish button commit for you.",
    createToken: "Create a token on GitHub",
    signIn: "Sign in",
    signingIn: "Checking with GitHub...",
    signOut: "Sign out",
    checking: "Checking your GitHub sign-in...",
    signedInAs: "Signed in as {{login}}",
    errorEmpty: "Paste a token first.",
    errorWrongAccount:
      "That token belongs to {{login}}, which can't read these drafts.",
    badge: "Draft",
    notice:
      "This is an unpublished draft. It is hidden from the site, but it is still served publicly — anyone with the link can read it.",
    empty: "No drafts right now.",
    publish: "Publish",
    publishing: "Publishing...",
    publishConfirm:
      "Publish “{{title}}” to the live site, dated today? This commits to GitHub straight away.",
    published: "Published. The site rebuilds in a minute or two.",
    publishFailed: "Could not publish: {{error}}",
  },
  a11y: {
    skipToContent: "Skip to content",
    openMenu: "Open menu",
    closeMenu: "Close menu",
    toggleTheme: "Toggle theme",
    searchPlaceholder: "Search posts...",
    noResults: "No results found",
    goToPreviousPage: "Go to previous page",
    goToNextPage: "Go to next page",
  },
  notFound: {
    title: "404 Not Found",
    message: "Page Not Found",
    goHome: "Go back home",
  },
} satisfies UIStrings;
