export default {
  async fetch(request, env) {
    const response = await env.ASSETS.fetch(request);
    const headers = new Headers(response.headers);
    const url = new URL(request.url);

    // Security headers
    headers.set("X-Content-Type-Options", "nosniff");
    headers.set("Referrer-Policy", "strict-origin-when-cross-origin");

    // Smart caching: long cache for media/figures, short revalidate for HTML/JSON
    if (url.pathname.startsWith("/media/") || url.pathname.startsWith("/figures/")) {
      headers.set("Cache-Control", "public, max-age=604800, stale-while-revalidate=86400");
    } else if (url.pathname.startsWith("/data/")) {
      headers.set("Cache-Control", "public, max-age=3600");
    }

    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers,
    });
  },
};
