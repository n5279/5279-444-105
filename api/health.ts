export default function handler(_req: any, res: any) {
  return res.status(200).json({
    ok: true,
    runtime: 'vercel-node',
    api: [
      '/api/gemini/generate-content',
      '/api/openai/chat-completions',
      '/api/openai/generate-image',
    ],
  });
}
