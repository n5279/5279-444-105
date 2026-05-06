const readLocalSetting = (primaryKey: string, fallbackKey?: string) => {
  const primary = localStorage.getItem(primaryKey);
  if (primary) return primary;
  const shared = localStorage.getItem('THIRD_PARTY_API_KEY');
  const sharedBaseUrl = localStorage.getItem('THIRD_PARTY_BASE_URL');
  if (primaryKey.toLowerCase().includes('api_key') && shared) return shared;
  if (primaryKey.toLowerCase().includes('base_url') && sharedBaseUrl) return sharedBaseUrl;
  return fallbackKey ? localStorage.getItem(fallbackKey) : null;
};

const getCustomOpenAISettings = () => {
  const envKey =
    process.env.GPT_API_KEY ||
    process.env.CUSTOM_API_KEY ||
    (import.meta as any).env?.VITE_GPT_API_KEY ||
    (import.meta as any).env?.VITE_CUSTOM_API_KEY;
  const localKey = readLocalSetting('GPT_API_KEY', 'CUSTOM_API_KEY');
  const apiKey = localKey || envKey;

  const localBaseUrl = readLocalSetting('GPT_API_BASE_URL', 'CUSTOM_API_BASE_URL');
  const baseURL = localBaseUrl || 'https://api.openai.com/v1';

  if (!apiKey) {
    console.warn("未找到 GPT API Key。请在设置中配置。");
  }

  return { apiKey: apiKey || '', baseURL };
};

const callCustomOpenAIProxy = async (endpoint: string, payload: Record<string, unknown>) => {
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      settings: getCustomOpenAISettings(),
      ...payload,
    }),
  });

  if (!response.ok) {
    let message = `Custom API request failed with status ${response.status}`;
    try {
      const errorData = await response.json();
      if (errorData?.error) {
        message = errorData.error;
      }
      const diagnostics = [
        errorData?.upstream?.status ? `故障码 ${errorData.upstream.status}` : '',
        errorData?.upstream?.code ? `代码 ${errorData.upstream.code}` : '',
        errorData?.requestedModel ? `请求模型 ${errorData.requestedModel}` : '',
        errorData?.resolvedModel ? `实际模型 ${errorData.resolvedModel}` : '',
      ].filter(Boolean).join('；');
      if (diagnostics) {
        message = `${message}（${diagnostics}）`;
      }
    } catch {
      // Ignore JSON parse failures and use the fallback message.
    }
    throw new Error(message);
  }

  return response.json();
};

/**
 * 调用自定义 OpenAI 兼容模型生成文本
 */
export const generateTextWithCustomOpenAI = async (
  prompt: string,
  images: string[] = [],
  model: string = 'gpt-5'
) => {
  const userContent =
    images.length > 0
      ? [
          { type: 'text', text: prompt },
          ...images.map((img) => ({
            type: 'image_url',
            image_url: { url: `data:image/jpeg;base64,${img}` },
          })),
        ]
      : prompt;

  const data = await callCustomOpenAIProxy('/api/openai/chat-completions', {
    request: {
      model,
      messages: [
        { role: 'system', content: 'You are a helpful assistant.' },
        { role: 'user', content: userContent },
      ],
      stream: false,
    },
  });

  return data?.content || '';
};

/**
 * 调用自定义 OpenAI 兼容模型生成图像
 */
export const generateImageWithCustomOpenAI = async (
  prompt: string,
  model: string = 'gpt-image-1',
  size: string = '1024x1024',
  images: { mimeType: string; data: string }[] = []
) => {
  const data = await callCustomOpenAIProxy('/api/openai/generate-image', {
    request: {
      model,
      prompt,
      size,
      images,
    },
  });

  return data?.b64_json || null;
};
