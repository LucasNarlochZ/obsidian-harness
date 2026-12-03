export interface Message {
  role: "system" | "user" | "assistant" | "tool";
  tool_call_id?: number;
  content: string;
}

export interface LLMProvider {
  generate(messages: Message[], tools: any): Promise<string>;
}
