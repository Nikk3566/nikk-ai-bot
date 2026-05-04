import { GoogleGenAI } from '@google/genai';
import dotenv from 'dotenv';
dotenv.config();

const genAI = new GoogleGenAI({ apiKey: process.env.GEMINI_API_KEY, apiVersion: 'v1beta' });

async function test() {
  try {
    const models = await genAI.models.list();
    const modelArray = models.pageInternal || [];
    console.log('ALL Available models:', modelArray.map(m => m.name).join(', '));
    
    const model = 'gemini-3-flash-preview';
    console.log(`Testing model: ${model}`);
    const chat = genAI.chats.create({
      model: model,
    });
    const result = await chat.sendMessage({ message: 'Hello' });
    console.log('Result:', result.text);
    console.log('History type:', typeof chat.history);
    console.log('History sample:', JSON.stringify(chat.history.slice(0, 2), null, 2));
  } catch (error) {
    console.error('Error:', error);
  }
}

test();
