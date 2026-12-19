// Task 7.8: the single place the JWT lives (login arrives with the auth UI;
// Tasks 7.9–7.11 pages read it through api/client.ts, never directly).

const TOKEN_KEY = "nexus_token";

export function getToken(): string | null {
  return window.localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string): void {
  window.localStorage.setItem(TOKEN_KEY, token);
}

export function clearToken(): void {
  window.localStorage.removeItem(TOKEN_KEY);
}
