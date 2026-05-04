import TelegramBot from 'node-telegram-bot-api';
import { GoogleGenAI } from '@google/genai';
import OpenAI from 'openai';
import dotenv from 'dotenv';
import http from 'http';

dotenv.config();

// ─── Configuration ────────────────────────────────────────────────────────────
const config = {
  telegramToken: process.env.TELEGRAM_TOKEN,
  geminiKey:     process.env.GEMINI_API_KEY,
  openaiKey:     process.env.OPENAI_API_KEY,
  ownerId:       process.env.OWNER_ID || '',
  systemInstruction: `You are NIKK AI, a world-class intelligent assistant created by NIKK. 
You have vision capabilities and can analyze images. 
Respond clearly, helpfully, and accurately. Keep responses concise unless detail is needed.`,

  // ✅ Only real, verified models from the API
  models: [
    { provider: 'gemini', name: 'gemini-2.5-flash',    label: 'Gemini 2.5 Flash'    },
    { provider: 'gemini', name: 'gemini-2.5-pro',      label: 'Gemini 2.5 Pro'      },
    { provider: 'gemini', name: 'gemini-3.1-pro-preview', label: 'Gemini 3.1 Pro'  },
    { provider: 'gemini', name: 'gemini-3-flash-preview', label: 'Gemini 3 Flash'  },
    { provider: 'gemini', name: 'gemini-2.0-flash',    label: 'Gemini 2.0 Flash'    },
    { provider: 'openai', name: 'gpt-4o-mini',         label: 'GPT-4o Mini'         },
  ]
};

if (!config.telegramToken) {
  console.error('❌ TELEGRAM_TOKEN is missing from .env');
  process.exit(1);
}
if (!config.geminiKey && !config.openaiKey) {
  console.error('❌ At least one of GEMINI_API_KEY or OPENAI_API_KEY is required in .env');
  process.exit(1);
}

// ─── Clients ──────────────────────────────────────────────────────────────────
const gemini = config.geminiKey
  ? new GoogleGenAI({ apiKey: config.geminiKey })
  : null;

const openai = config.openaiKey
  ? new OpenAI({ apiKey: config.openaiKey })
  : null;

const bot = new TelegramBot(config.telegramToken, { polling: true });

// ─── State ────────────────────────────────────────────────────────────────────
let preferredModelIdx = 0;
const chatHistories = new Map(); // chatId → [{role, parts:[{text}]}]

// ─── Helpers ──────────────────────────────────────────────────────────────────
const toOpenAIMessages = (history) =>
  history
    .filter(h => h.parts?.[0]?.text)
    .map(h => ({
      role:    h.role === 'model' ? 'assistant' : 'user',
      content: h.parts[0].text,
    }));

const mdToHtml = (text = '') =>
  text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/\*\*(.*?)\*\*/g, '<b>$1</b>')
    .replace(/\*(.*?)\*/g,     '<i>$1</i>')
    .replace(/`(.*?)`/g,       '<code>$1</code>');

const safeSend = async (chatId, text) => {
  if (!text) return;
  const chunks = text.match(/[\s\S]{1,4000}/g) || [];
  for (const chunk of chunks) {
    try {
      await bot.sendMessage(chatId, mdToHtml(chunk), { parse_mode: 'HTML' });
    } catch {
      try {
        await bot.sendMessage(chatId, chunk.replace(/[*_`]/g, ''));
      } catch (e) {
        console.error('Send failed:', e.message);
      }
    }
  }
};

// Download an image from Telegram as base64
const getImageAsBase64 = async (fileId) => {
  const file = await bot.getFile(fileId);
  const url  = `https://api.telegram.org/file/bot${config.telegramToken}/${file.file_path}`;
  const res  = await fetch(url);
  const buf  = await res.arrayBuffer();
  return {
    base64:   Buffer.from(buf).toString('base64'),
    mimeType: 'image/jpeg',
  };
};

// ─── AI Call ──────────────────────────────────────────────────────────────────
const askAI = async (chatId, userText, photoFileId = null) => {
  if (!chatHistories.has(chatId)) chatHistories.set(chatId, []);
  const history = chatHistories.get(chatId);

  let attempts = 0;
  const errors = [];

  while (attempts < config.models.length) {
    const idx   = (preferredModelIdx + attempts) % config.models.length;
    const model = config.models[idx];

    // Skip OpenAI if there's an image (no vision in this integration)
    if (model.provider === 'openai' && photoFileId) {
      attempts++;
      continue;
    }

    try {
      let responseText = '';

      // ── Gemini ──────────────────────────────────────────────────────────────
      if (model.provider === 'gemini') {
        if (!gemini) throw new Error('Gemini client not configured');

        // Build the user parts
        const userParts = [];
        if (userText)    userParts.push({ text: userText });
        if (photoFileId) {
          const { base64, mimeType } = await getImageAsBase64(photoFileId);
          userParts.push({ inlineData: { data: base64, mimeType } });
        }
        if (!userParts.length) userParts.push({ text: 'Hello' });

        // Build contents array: history + new user turn
        const contents = [
          ...history,
          { role: 'user', parts: userParts },
        ];

        const currentDate = new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });
        const dynamicSystemInstruction = `${config.systemInstruction}\n\nCurrent Date: ${currentDate}. You have access to real-time information via Google Search. Provide up-to-date and accurate answers.`;

        const result = await gemini.models.generateContent({
          model:    model.name,
          contents: contents,
          config: {
            systemInstruction: dynamicSystemInstruction,
            maxOutputTokens:   2048,
            tools: [{ googleSearch: {} }],
          },
        });

        responseText = result.text;

        // Persist to history
        history.push({ role: 'user',  parts: userParts });
        history.push({ role: 'model', parts: [{ text: responseText }] });

        // Keep last 40 turns (20 exchanges) to avoid token bloat
        if (history.length > 40) history.splice(0, history.length - 40);
        chatHistories.set(chatId, history);
      }

      // ── OpenAI ──────────────────────────────────────────────────────────────
      else if (model.provider === 'openai') {
        if (!openai) throw new Error('OpenAI client not configured');

        const currentDate = new Date().toLocaleDateString('en-US', { weekday: 'long', year: 'numeric', month: 'long', day: 'numeric' });
        const dynamicSystemInstruction = `${config.systemInstruction}\n\nCurrent Date: ${currentDate}.`;

        const completion = await openai.chat.completions.create({
          model: model.name,
          messages: [
            { role: 'system', content: dynamicSystemInstruction },
            ...toOpenAIMessages(history),
            { role: 'user', content: userText || '[Image]' },
          ],
          max_tokens: 2000,
        });

        responseText = completion.choices[0].message.content;

        history.push({ role: 'user',  parts: [{ text: userText || '[Image]' }] });
        history.push({ role: 'model', parts: [{ text: responseText }] });
        if (history.length > 40) history.splice(0, history.length - 40);
        chatHistories.set(chatId, history);
      }

      // ── Success ─────────────────────────────────────────────────────────────
      preferredModelIdx = idx; // stick to the working model
      console.log(`✅ [${model.label}] responded to chat ${chatId}`);
      return responseText;

    } catch (error) {
      const msg = error.message || '';
      const short = msg.includes('429') || msg.toLowerCase().includes('quota')
        ? 'quota/rate-limit'
        : msg.includes('404')
          ? 'model not found'
          : msg.substring(0, 60);

      console.warn(`⚠️  [${model.label}] failed: ${short}`);
      errors.push(`${model.label}: ${short}`);
      attempts++;
    }
  }

  // All models exhausted
  return null; // caller will handle
};

// ─── Message Handler ──────────────────────────────────────────────────────────
bot.on('message', async (msg) => {
  const chatId  = msg.chat.id;
  const isOwner = msg.from?.id?.toString() === config.ownerId;
  const text    = msg.text || msg.caption || '';
  const photo   = msg.photo?.[msg.photo.length - 1] ?? null;

  // ── Commands ─────────────────────────────────────────────────────────────
  if (text === '/start') {
    return safeSend(chatId,
      `🚀 <b>NIKK AI</b> is online!\n\n` +
      `I can:\n• 💬 Chat in any language\n• 🖼️ Analyze images\n• 🧠 Remember our conversation\n\n` +
      `<i>Powered by Gemini 2.5 &amp; GPT-4o</i>`
    );
  }

  if (text === '/reset') {
    chatHistories.delete(chatId);
    return bot.sendMessage(chatId, '🔄 Memory cleared. Starting fresh!');
  }

  if (text === '/model') {
    const current = config.models[preferredModelIdx];
    return bot.sendMessage(chatId, `🤖 Currently using: <b>${current.label}</b>`, { parse_mode: 'HTML' });
  }

  if (text === '/id') {
    return bot.sendMessage(chatId,
      `Your Telegram ID: <code>${msg.from.id}</code>`, { parse_mode: 'HTML' }
    );
  }

  if (text === '/stats' && isOwner) {
    const current = config.models[preferredModelIdx];
    return bot.sendMessage(chatId,
      `📊 <b>Bot Stats</b>\n\n` +
      `Active chats: ${chatHistories.size}\n` +
      `Current model: ${current.label}\n` +
      `Models available: ${config.models.length}`,
      { parse_mode: 'HTML' }
    );
  }

  // Ignore non-text, non-photo messages
  if (!text && !photo) return;

  // Show typing indicator
  bot.sendChatAction(chatId, 'typing').catch(() => {});

  const response = await askAI(chatId, text, photo?.file_id ?? null);

  if (response) {
    await safeSend(chatId, response);
  } else {
    const msg2 = isOwner
      ? '⚠️ <b>All models failed.</b> Check the console for details.'
      : '⚠️ I\'m temporarily at capacity. Please try again in a moment!';
    await safeSend(chatId, msg2);
  }
});

// ─── Error Handlers ───────────────────────────────────────────────────────────
bot.on('polling_error', (e) => console.error('Polling error:', e.code, e.message));
process.on('unhandledRejection', (r) => console.error('Unhandled rejection:', r));
process.on('uncaughtException',  (e) => console.error('Uncaught exception:', e.message));

// ─── Health Check Server ──────────────────────────────────────────────────────
const port = process.env.PORT || 3000;
http.createServer((req, res) => {
  res.writeHead(200, { 'Content-Type': 'application/json' });
  res.end(JSON.stringify({
    status:  'ok',
    bot:     'NIKK AI',
    model:   config.models[preferredModelIdx].label,
    uptime:  Math.floor(process.uptime()) + 's',
  }));
}).listen(port, () => {
  console.log(`📡 Health check: http://localhost:${port}`);
});

// ─── Keep-Alive Self-Ping (for Render free tier) ─────────────────────────────
const RENDER_URL = process.env.RENDER_EXTERNAL_URL;
if (RENDER_URL) {
  setInterval(() => {
    fetch(RENDER_URL).catch(() => {});
  }, 10 * 60 * 1000); // every 10 minutes
}

console.log('🚀 NIKK AI Bot is LIVE!');
console.log(`📋 Models loaded: ${config.models.map(m => m.label).join(', ')}`);
