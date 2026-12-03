export interface Message {
  role: "system" | "user" | "assistant" | "tool";
  tool_call_id?: string;
  content: string;
}

export interface LLMProvider {
  generate(messages: Message[], tools: any): Promise<string>;
}
