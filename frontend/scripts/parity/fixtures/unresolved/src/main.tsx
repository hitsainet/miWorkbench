export async function send(url: string) {
  await fetch(url, { method: 'POST' });
}
void send('/api/v1/x');
