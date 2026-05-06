import { handleGeminiGenerateContent, sendJson } from '../_shared';

export const config = {
  maxDuration: 60,
};

export default async function handler(req: any, res: any) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const response = await handleGeminiGenerateContent(req.body || {});
  return sendJson(res, response);
}
