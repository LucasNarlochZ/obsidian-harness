import OpenAI from "openai";
import type { LLMProvider, Message } from "./interfaces.js";
import type { ChatCompletionMessageToolCall } from "openai/resources";

interface ProviderResponse {
  toolCalls: ChatCompletionMessageToolCall[];
  content: string | null | undefined;
}

export class OpenAICompatibleProvider {
  private readonly client: OpenAI;

  constructor(
    apiKey: string,
    private readonly model: string,
    baseURL?: string,
  ) {
    this.client = new OpenAI({
      apiKey,
      ...(baseURL ? { baseURL } : {}),
    });
  }

  async generate(messages: Message[], tools: any): Promise<ProviderResponse> {
    const response = await this.client.chat.completions.create({
      model: this.model,
      messages,
      tools,
    });

    const message = response.choices[0]?.message;

    return {
      toolCalls: message?.tool_calls ?? [],
      content: message?.content,
    };
  }
}
