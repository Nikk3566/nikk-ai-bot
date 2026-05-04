import OpenAI from 'openai';
import dotenv from 'dotenv';
dotenv.config();

const openai = new OpenAI({ apiKey: process.env.OPENAI_API_KEY });

async function test() {
  try {
    const model = 'gpt-4o';
    console.log(`Testing model: ${model}`);
    const completion = await openai.chat.completions.create({
      model: model,
      messages: [{ role: 'user', content: 'Hello' }],
    });
    console.log('Result:', completion.choices[0].message.content);
  } catch (error) {
    console.error('Error:', error);
  }
}

test();
