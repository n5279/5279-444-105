import { handleOpenAIChatCompletions, sendJson } from '../_shared';

export const config = {
  maxDuration: 60,
};

export default async function handler(req: any, res: any) {
  if (req.method !== 'POST') {
    res.setHeader('Allow', 'POST');
    return res.status(405).json({ error: 'Method not allowed' });
  }

  const response = await handleOpenAIChatCompletions(req.body || {});
  return sendJson(res, response);
}
