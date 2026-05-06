import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';

export type JsonResponse = {
  status: number;
  body: Record<string, unknown>;
};

export const sendJson = (res: any, response: JsonResponse) => {
  res.status(response.status).json(response.body);
};

const getErrorStatus = (error: any) => error?.status || error?.statusCode || error?.response?.status || 500;

const getProviderErrorPayload = (error: any) =>
  error?.error ||
  error?.response?.data ||
  error?.body ||
  error?.cause ||
  null;

const toSerializableError = (error: any) => ({
  message: error?.message || String(error),
  status: getErrorStatus(error),
  code: error?.code || error?.error?.code || error?.response?.data?.error?.code || null,
  type: error?.type || error?.error?.type || error?.response?.data?.error?.type || null,
  providerError: getProviderErrorPayload(error),
});

const formatUpstreamError = (prefix: string, error: any) => {
  const info = toSerializableError(error);
  return `${prefix}: upstream status ${info.status}${info.code ? `, code ${info.code}` : ''}. ${info.message}`;
};

const normalizeGeminiBaseUrl = (baseUrl?: string | null) => {
  if (!baseUrl) return undefined;
  return baseUrl
    .trim()
    .replace(/\/+$/, '')
    .replace(/\/(v1|v1beta|v1alpha)$/i, '');
};

const normalizeGeminiModelName = (model?: string | null) => {
  if (!model) return '';
  return model.trim().replace(/^models\//i, '').replace(/^\/+/, '');
};

const buildGeminiModelCandidates = (model?: string | null) => {
  const normalized = normalizeGeminiModelName(model);
  if (!normalized) return [];

  const candidates = new Set<string>([normalized]);
  if (normalized.startsWith('google/')) {
    candidates.add(normalized.replace(/^google\//i, ''));
  } else if (normalized.startsWith('gemini-')) {
    candidates.add(`google/${normalized}`);
  }

  return Array.from(candidates);
};

const normalizeGeminiContents = (contents: unknown) => {
  if (typeof contents === 'string') {
    return [{ role: 'user', parts: [{ text: contents }] }];
  }

  if (Array.isArray(contents)) {
    return contents.map((item: any) => {
      if (item?.role === 'user' || item?.role === 'model') return item;
      return { ...item, role: 'user' };
    });
  }

  if (contents && typeof contents === 'object' && 'parts' in (contents as any)) {
    return [{ role: 'user', ...(contents as any) }];
  }

  return [{ role: 'user', parts: [{ text: String(contents ?? '') }] }];
};

const normalizeOpenAIBaseUrl = (baseUrl?: string | null) => {
  if (!baseUrl) return undefined;
  return baseUrl
    .trim()
    .replace(/\/+$/, '')
    .replace(/\/chat\/completions$/i, '')
    .replace(/\/responses$/i, '')
    .replace(/\/images\/generations$/i, '')
    .replace(/\/images\/edits$/i, '');
};

const normalizeOpenAIModelName = (model?: string | null) => {
  if (!model) return '';
  return model.trim().replace(/^models\//i, '').replace(/^\/+/, '');
};

const normalizeOpenAIImageModelName = (model?: string | null) => {
  const normalized = normalizeOpenAIModelName(model);
  return normalized || 'gpt-image-1';
};

const isOpenAIImageGenerationModel = (model?: string | null) =>
  /(^|\/)gpt-image/i.test(model || '');

const createGeminiProxyClient = (settings: { apiKey?: string; baseUrl?: string; apiVersion?: string }) => {
  if (!settings.apiKey) {
    throw new Error('Gemini API Key is required');
  }

  const normalizedBaseUrl = normalizeGeminiBaseUrl(settings.baseUrl);
  const apiVersion = settings.apiVersion || 'v1beta';
  const options: any = {
    apiKey: settings.apiKey,
    apiVersion,
  };

  if (normalizedBaseUrl || apiVersion) {
    options.httpOptions = {};
    if (normalizedBaseUrl) {
      options.httpOptions.baseUrl = normalizedBaseUrl;
    }
    if (apiVersion) {
      options.httpOptions.apiVersion = apiVersion;
    }
  }

  return new GoogleGenAI(options);
};

const createOpenAIProxyClient = (settings: { apiKey?: string; baseUrl?: string }) => {
  if (!settings.apiKey) {
    throw new Error('GPT API Key is required');
  }

  return new OpenAI({
    apiKey: settings.apiKey,
    baseURL: normalizeOpenAIBaseUrl(settings.baseUrl) || 'https://api.openai.com/v1',
  });
};

const generateGeminiWithModelFallback = async (
  ai: GoogleGenAI,
  request: { model: string; contents: unknown; config?: unknown }
) => {
  const candidates = buildGeminiModelCandidates(request.model);
  const normalizedContents = normalizeGeminiContents(request.contents);
  let lastError: any = null;

  for (const candidate of candidates) {
    try {
      return await ai.models.generateContent({
        ...request,
        model: candidate,
        contents: normalizedContents,
      } as any);
    } catch (error: any) {
      lastError = error;
      const message = String(error?.message || '').toLowerCase();
      const isUnsupportedModel = error?.status === 404 || message.includes('unsupported model') || message.includes('not found');
      if (!isUnsupportedModel) {
        throw error;
      }
    }
  }

  throw lastError || new Error('Gemini proxy request failed');
};

const extractTextContent = (content: any): string => {
  if (!content) return '';
  if (typeof content === 'string') return content;
  if (Array.isArray(content)) {
    return content
      .map((item) => {
        if (typeof item === 'string') return item;
        if (item?.type === 'text' && typeof item.text === 'string') return item.text;
        if (typeof item?.content === 'string') return item.content;
        return '';
      })
      .join('\n')
      .trim();
  }
  return '';
};

const fetchImageAsBase64 = async (url: string) => {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch generated image URL: ${response.status}`);
  }
  const arrayBuffer = await response.arrayBuffer();
  return Buffer.from(arrayBuffer).toString('base64');
};

const extractGeneratedImageBase64 = async (responseText: string) => {
  const base64Match = responseText.match(/data:image\/[^;]+;base64,([a-zA-Z0-9+/=]+)/);
  if (base64Match?.[1]) return base64Match[1];

  const markdownUrlMatch = responseText.match(/!\[.*?\]\((https?:\/\/[^\)]+)\)/);
  if (markdownUrlMatch?.[1]) {
    return fetchImageAsBase64(markdownUrlMatch[1]);
  }

  const rawUrlMatch = responseText.match(/https?:\/\/\S+/);
  if (rawUrlMatch?.[0]) {
    return fetchImageAsBase64(rawUrlMatch[0]);
  }

  const trimmed = responseText.trim();
  if (/^[a-zA-Z0-9+/=]+$/.test(trimmed) && trimmed.length > 100) {
    return trimmed;
  }

  throw new Error(`Could not extract image from provider response: ${trimmed.substring(0, 120)}...`);
};

const extensionFromMimeType = (mimeType: string) => {
  if (/png/i.test(mimeType)) return 'png';
  if (/webp/i.test(mimeType)) return 'webp';
  if (/gif/i.test(mimeType)) return 'gif';
  return 'jpg';
};

const callOpenAIImageEdits = async ({
  settings,
  model,
  prompt,
  size,
  images,
}: {
  settings: { apiKey?: string; baseURL?: string; baseUrl?: string };
  model: string;
  prompt: string;
  size?: string;
  images: { mimeType: string; data: string }[];
}) => {
  const baseUrl = normalizeOpenAIBaseUrl(settings.baseURL || settings.baseUrl) || 'https://api.openai.com/v1';
  const formData = new FormData();
  formData.append('model', model);
  formData.append('prompt', prompt);
  if (size) {
    formData.append('size', size);
  }

  images.forEach((image, index) => {
    const bytes = Buffer.from(image.data, 'base64');
    const file = new File([bytes], `reference-${index + 1}.${extensionFromMimeType(image.mimeType)}`, {
      type: image.mimeType,
    });
    formData.append('image', file);
  });

  const response = await fetch(`${baseUrl}/images/edits`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${settings.apiKey}`,
    },
    body: formData,
  });

  const responseText = await response.text();
  let responseJson: any = null;
  try {
    responseJson = responseText ? JSON.parse(responseText) : null;
  } catch {
    // Keep raw text fallback below.
  }

  if (!response.ok) {
    const upstreamMessage =
      responseJson?.error?.message ||
      responseJson?.error ||
      responseText ||
      `OpenAI-compatible image edit failed with status ${response.status}`;
    const error: any = new Error(upstreamMessage);
    error.status = response.status;
    throw error;
  }

  const imageData = responseJson?.data?.[0];
  const b64_json = imageData?.b64_json || (imageData?.url ? await fetchImageAsBase64(imageData.url) : null);
  if (!b64_json) {
    throw new Error('No image data returned from provider.');
  }

  return { b64_json, raw: responseJson };
};

export const handleOpenAIChatCompletions = async (body: any): Promise<JsonResponse> => {
  try {
    const { settings, request } = body as {
      settings?: { apiKey?: string; baseURL?: string; baseUrl?: string };
      request?: { model?: string; messages?: unknown[]; stream?: boolean };
    };

    if (!settings?.apiKey) return { status: 400, body: { error: 'Missing GPT API key' } };
    if (!request?.model) return { status: 400, body: { error: 'Missing GPT model' } };

    const openai = createOpenAIProxyClient({
      apiKey: settings.apiKey,
      baseUrl: settings.baseURL || settings.baseUrl,
    });
    const model = normalizeOpenAIModelName(request.model);
    const completion = await openai.chat.completions.create({
      ...(request as any),
      model,
    });
    const content = extractTextContent(completion.choices?.[0]?.message?.content);

    return { status: 200, body: { content, raw: completion, model } };
  } catch (error: any) {
    const status = error?.status || 500;
    const message =
      status === 404
        ? 'OpenAI-compatible text endpoint returned 404. Please make sure Base URL is the root path (for example ending at /v1), not /images/generations or /images/edits.'
        : formatUpstreamError('OpenAI proxy chat completion failed', error);
    return { status, body: { error: message, upstream: toSerializableError(error), details: error?.stack || null } };
  }
};

export const handleOpenAIImageGeneration = async (body: any): Promise<JsonResponse> => {
  let requestedModel = '';
  let resolvedModel = '';
  try {
    const { settings, request } = body as {
      settings?: { apiKey?: string; baseURL?: string; baseUrl?: string };
      request?: {
        model?: string;
        prompt?: string;
        size?: string;
        images?: { mimeType: string; data: string }[];
      };
    };

    if (!settings?.apiKey) return { status: 400, body: { error: 'Missing GPT API key' } };
    if (!request?.model) return { status: 400, body: { error: 'Missing GPT image model' } };

    const openai = createOpenAIProxyClient({
      apiKey: settings.apiKey,
      baseUrl: settings.baseURL || settings.baseUrl,
    });

    requestedModel = request.model || '';
    const model = normalizeOpenAIImageModelName(requestedModel);
    resolvedModel = model;
    const prompt = request.prompt || '';
    const images = request.images || [];
    const isImageGenerationModel = isOpenAIImageGenerationModel(model);

    if (!isImageGenerationModel && (model.includes('gemini') || model.includes('flash-image') || images.length > 0)) {
      const content: any[] = [{ type: 'text', text: prompt }];
      for (const image of images) {
        content.push({
          type: 'image_url',
          image_url: {
            url: `data:${image.mimeType};base64,${image.data}`,
          },
        });
      }

      const completion = await openai.chat.completions.create({
        model,
        messages: [{ role: 'user', content }],
      } as any);

      const responseText = extractTextContent(completion.choices?.[0]?.message?.content);
      const b64_json = await extractGeneratedImageBase64(responseText);

      return { status: 200, body: { b64_json, raw: completion } };
    }

    if (isImageGenerationModel && images.length > 0) {
      const editedImage = await callOpenAIImageEdits({
        settings,
        model,
        prompt,
        size: request.size || '1024x1024',
        images,
      });

      return { status: 200, body: editedImage };
    }

    const imageResponse = await openai.images.generate({
      model,
      prompt,
      size: (request.size || '1024x1024') as any,
    } as any);

    const imageData = imageResponse.data?.[0];
    const b64_json = imageData?.b64_json || (imageData?.url ? await fetchImageAsBase64(imageData.url) : null);
    if (!b64_json) throw new Error('No image data returned from provider.');

    return { status: 200, body: { b64_json, raw: imageResponse } };
  } catch (error: any) {
    const status = getErrorStatus(error);
    return {
      status,
      body: {
        error: formatUpstreamError('OpenAI proxy image generation failed', error),
        requestedModel,
        resolvedModel,
        upstream: toSerializableError(error),
        details: error?.stack || null,
      },
    };
  }
};

export const handleGeminiGenerateContent = async (body: any): Promise<JsonResponse> => {
  try {
    const { settings, request } = body as {
      settings?: { apiKey?: string; baseUrl?: string; apiVersion?: string };
      request?: { model: string; contents: unknown; config?: unknown };
    };

    if (!settings?.apiKey) return { status: 400, body: { error: 'Missing Gemini API key' } };
    if (!request?.model) return { status: 400, body: { error: 'Missing Gemini model' } };

    const ai = createGeminiProxyClient(settings);
    const response = await generateGeminiWithModelFallback(ai, request);

    return {
      status: 200,
      body: {
        text: response.text ?? null,
        candidates: response.candidates ?? [],
        usageMetadata: (response as any).usageMetadata ?? null,
      },
    };
  } catch (error: any) {
    const status = getErrorStatus(error);
    return {
      status,
      body: {
        error: formatUpstreamError('Gemini proxy request failed', error),
        upstream: toSerializableError(error),
        details: error?.stack || null,
      },
    };
  }
};
