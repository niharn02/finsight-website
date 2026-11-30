// Shared Supabase client setup for the Render-hosted FinSight website.
// Production uses the production Supabase project; local testing uses the isolated test project.
const PRODUCTION_HOST = "finsight-dashboard-xtk6.onrender.com";
const PRODUCTION_SUPABASE_URL = "https://iglfciogemwqpfhqhwkl.supabase.co";
const PRODUCTION_PUBLISHABLE_KEY = "sb_publishable_Bhz5fQTPgDVLG2MToojskg_s2gZkug3";
const TEST_SUPABASE_URL = "https://lzhmdjqvjantmkmlgbej.supabase.co";
const TEST_PUBLISHABLE_KEY = "sb_publishable_Tf0pJqN4idxzkUXvUy_1bw_WqVjkuSp";

const isProductionHost = location.hostname === PRODUCTION_HOST;
const SUPABASE_URL = isProductionHost ? PRODUCTION_SUPABASE_URL : TEST_SUPABASE_URL;
const SUPABASE_PUBLISHABLE_KEY = isProductionHost ? PRODUCTION_PUBLISHABLE_KEY : TEST_PUBLISHABLE_KEY;

// Render website and dashboard share an origin. Local standalone testing is retained.
const ALLOWED_DASHBOARD_ORIGINS = new Set([
  location.origin,
  "https://finsight-dashboard-xtk6.onrender.com",
  "http://localhost:5000",
  "http://127.0.0.1:5000"
]);
const DEFAULT_DASHBOARD_ORIGIN = location.origin;

window.supabaseClient = supabase.createClient(
  SUPABASE_URL,
  SUPABASE_PUBLISHABLE_KEY
);

// Allow only known page destinations for post-login navigation.
const ALLOWED_RETURN_PAGES = new Set([
  "dashboard", "dashboard.html", "transactions.html", "analytics.html",
  "budget.html", "admin_access.html"
]);

function finsightReturnPage() {
  const params = new URLSearchParams(location.search);
  const candidate = params.get("return") || params.get("return_page") || "";
  return ALLOWED_RETURN_PAGES.has(candidate) ? candidate : "dashboard";
}

// Accept only allowlisted dashboard origins. Page names are not origins.
function finsightReturnOrigin() {
  const candidate = new URLSearchParams(location.search).get("return_origin");
  return ALLOWED_DASHBOARD_ORIGINS.has(candidate)
    ? candidate
    : DEFAULT_DASHBOARD_ORIGIN;
}

// Exchange Supabase session for a one-time dashboard handoff.
async function finsightHandoff(session) {
  if (!session?.access_token) {
    throw new Error("No active authentication session.");
  }

  const targetOrigin = finsightReturnOrigin();

  const response = await fetch(targetOrigin + "/auth/handoff/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      access_token: session.access_token,
      refresh_token: session.refresh_token,
      return_origin: targetOrigin,
      return_page: finsightReturnPage()
    })
  });

  const payload = await response.json().catch(() => ({}));

  if (!response.ok || !payload.redirect_url) {
    const accessError = new Error(
      payload.error || "Dashboard sign-in handoff failed."
    );
    accessError.accessStatus = payload.access_status || null;
    throw accessError;
  }

  location.assign(payload.redirect_url);
}

document.addEventListener("DOMContentLoaded", async () => {
  const client = window.supabaseClient;
  const status = document.getElementById("auth-message");

  const message = (text, error = false) => {
    if (status) {
      status.textContent = text;
      status.className =
        "mt-3 text-sm " + (error ? "text-red-600" : "text-primary");
    }
  };

  // OAuth callback URL for the locally hosted frontend.
  const callbackUrl = () =>
    location.origin +
    "/sign_in.html?handoff=1&return_origin=" +
    encodeURIComponent(finsightReturnOrigin()) +
    "&return_page=" + encodeURIComponent(finsightReturnPage());

  // Google OAuth; prompt Google to show the account chooser each time.
  document.querySelectorAll("[data-google-auth]").forEach(button =>
    button.addEventListener("click", async () => {
      button.disabled = true;
      message("Redirecting to Google...");

      const { error } = await client.auth.signInWithOAuth({
        provider: "google",
        options: {
          redirectTo: callbackUrl(),
          queryParams: {
            prompt: "select_account"
          }
        }
      });

      if (error) {
        message(error.message, true);
        button.disabled = false;
      }
    })
  );

  // Retrieve the existing authentication session.
  const {
    data: { session }
  } = await client.auth.getSession();

  // Complete OAuth or token-based handoff.
  if (
    session &&
    (
      new URLSearchParams(location.search).has("handoff") ||
      location.hash.includes("access_token")
    )
  ) {
    message("Signed in. Opening dashboard...");

    try {
      await finsightHandoff(session);
    } catch (e) {
      message(
        e.accessStatus === "pending"
          ? "Your FinSight account is awaiting administrator approval. You can sign in again after approval."
          : e.accessStatus === "rejected"
          ? "Your access request was rejected. Please contact the administrator."
          : e.accessStatus === "revoked"
          ? "Your FinSight access has been revoked. Please contact the administrator."
          : e.message,
        true
      );
    }
  }

  // Email/password sign-in.
  const form = document.getElementById("signin-form");

  if (form) {
    form.addEventListener("submit", async event => {
      event.preventDefault();

      const btn = form.querySelector('[type="submit"]');
      btn.disabled = true;
      message("Signing in...");

      const { data, error } = await client.auth.signInWithPassword({
        email: document.getElementById("email").value.trim(),
        password: document.getElementById("password").value
      });

      if (error) {
        message(error.message, true);
        btn.disabled = false;
        return;
      }

      try {
        await finsightHandoff(data.session);
      } catch (e) {
        message(e.message, true);
        btn.disabled = false;
      }
    });
  }

  // Email/password signup.
  const signup = document.getElementById("signup-form");

  if (signup) {
    signup.addEventListener("submit", async event => {
      event.preventDefault();

      const btn = signup.querySelector('[type="submit"]');
      btn.disabled = true;

      const fullName = document.getElementById("full-name").value.trim();
      const email = document.getElementById("email").value.trim();
      const password = document.getElementById("password").value;
      const confirm = document.getElementById("confirm-password").value;

      // Validate required fields before calling Supabase Auth.
      if (!fullName) {
        message("Please enter your full name.", true);
        btn.disabled = false;
        return;
      }

      if (password !== confirm) {
        message("Passwords do not match.", true);
        btn.disabled = false;
        return;
      }

      message("Creating your account...");

      const { data, error } = await client.auth.signUp({
        email,
        password,
        options: {
          // Store the display name as signup metadata.
          data: { full_name: fullName },
          emailRedirectTo: callbackUrl()
        }
      });

      if (error) {
        message(error.message, true);
        btn.disabled = false;
        return;
      }

      // Supabase returns an empty identities array for an email that already
      // exists in some signup configurations; do not treat this as success.
      if (data?.user && Array.isArray(data.user.identities) && data.user.identities.length === 0) {
        message("An account with this email already exists. Please sign in instead.", true);
        btn.disabled = false;
        return;
      }

      // Email confirmation is required when Supabase does not return a session.
      if (!data.session) {
        message("Account created. Check your email to confirm, then sign in.", false);
        btn.disabled = false;
        return;
      }

      // Complete the approved-account handoff if signup returns a session.
      try {
        await finsightHandoff(data.session);
      } catch (e) {
        message(
          e.accessStatus === "rejected"
            ? "Your access request was rejected. Please contact the administrator."
            : e.accessStatus === "revoked"
            ? "Your FinSight access has been revoked. Please contact the administrator."
            : e.accessStatus === "pending"
            ? "Your account is awaiting administrator approval."
            : e.message,
          true
        );
        btn.disabled = false;
      }
    });
  }

// Password reset.
  const reset = document.getElementById("forgot-password");

  if (reset) {
    reset.addEventListener("click", async () => {
      const email = document.getElementById("email").value.trim();

      if (!email) {
        message("Enter your email address first.", true);
        return;
      }

      const { error } = await client.auth.resetPasswordForEmail(email, {
        redirectTo: location.origin + "/sign_in.html"
      });

      message(
        error ? error.message : "Password reset email sent.",
        !!error
      );
    });
  }
});
