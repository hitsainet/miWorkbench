export const API_V1_BASE = '/api/v1';

export async function fetchAPI<T>(endpoint: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API_V1_BASE}${endpoint}`, options);
  return response.json() as Promise<T>;
}
