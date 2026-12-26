import { afterEach, beforeAll, beforeEach, expect, it } from "vite-plus/test";
import { initLogger } from "../../logger/core";
import { _exportsForTestingOnly } from "../../logger/testing";
import { configureNode } from "../../node/config";
import { wrapAnthropic } from "../../wrappers/anthropic";

configureNode();

let backgroundLogger: ReturnType<
  typeof _exportsForTestingOnly.useTestBackgroundLogger
>;
beforeAll(async () => {
  await _exportsForTestingOnly.simulateLoginForTests();
});
beforeEach(() => {
  backgroundLogger = _exportsForTestingOnly.useTestBackgroundLogger();
  initLogger({ projectName: "anthropic-usage", projectId: "test-project-id" });
});
afterEach(() => {
  _exportsForTestingOnly.clearTestBackgroundLogger();
});

function clientReturning<T>(response: T) {
  const messages = { create: async (_params: unknown) => response };
  return wrapAnthropic({ messages, beta: { messages } });
}

it("counts compaction without counting the message twice", async () => {
  const message = {
    role: "assistant",
    content: [],
    usage: {
      input_tokens: 23_000,
      output_tokens: 1_000,
      iterations: [
        { type: "compaction", input_tokens: 180_000, output_tokens: 3_500 },
        { type: "message", input_tokens: 23_000, output_tokens: 1_000 },
      ],
    },
  };
  const client = clientReturning(message);

  expect(await client.beta.messages.create({ messages: [] })).toBe(message);
  const [span] = await backgroundLogger.drain();
  expect(span).toMatchObject({
    metrics: {
      prompt_tokens: 203_000,
      completion_tokens: 4_500,
      tokens: 207_500,
    },
  });
});

it("attributes advisor usage to its own model and keeps executor metrics separate", async () => {
  const usage = {
    input_tokens: 20,
    output_tokens: 7,
    iterations: [
      { type: "message", input_tokens: 12, output_tokens: 4 },
      {
        type: "advisor_message",
        model: "claude-opus-5-6",
        input_tokens: 30,
        output_tokens: 10,
        cache_read_input_tokens: 5,
      },
      { type: "message", input_tokens: 8, output_tokens: 3 },
    ],
  };
  const client = clientReturning({ role: "assistant", content: [], usage });
  await client.beta.messages.create({
    messages: [],
    model: "claude-sonnet-5-6",
  });
  const [span] = await backgroundLogger.drain();
  expect(span).toMatchObject({
    metrics: {
      prompt_tokens: 20,
      completion_tokens: 7,
      tokens: 27,
      advisor_prompt_tokens: 35,
      advisor_prompt_cached_tokens: 5,
      advisor_completion_tokens: 10,
      advisor_tokens: 45,
    },
    metadata: {
      model: "claude-sonnet-5-6",
      advisor_usage: [
        { model: "claude-opus-5-6", prompt_tokens: 35, completion_tokens: 10 },
      ],
    },
  });
});

it("keeps executor totals when iterations contain only messages or invalid counts", async () => {
  const usage = {
    input_tokens: 4,
    output_tokens: 2,
    iterations: [
      { type: "message", input_tokens: 4, output_tokens: 2 },
      { type: "fallback_message", input_tokens: 5, output_tokens: 3 },
      { type: "compaction", input_tokens: "5", output_tokens: NaN },
      { type: "advisor_message", model: "invalid" },
      null,
    ],
  };
  const client = clientReturning({ role: "assistant", content: [], usage });
  await client.beta.messages.create({ messages: [] });
  const [span] = await backgroundLogger.drain();
  expect(span).toMatchObject({
    metrics: { prompt_tokens: 4, completion_tokens: 2, tokens: 6 },
  });
  expect(span).not.toHaveProperty("metadata.advisor_usage");
  expect(span).not.toHaveProperty("metrics.advisor_tokens");
});

it("applies the latest iteration snapshot once across partial stream updates", async () => {
  const compaction = {
    type: "compaction",
    input_tokens: 100,
    output_tokens: 10,
    cache_read_input_tokens: 4,
    cache_creation_input_tokens: 6,
    cache_creation: { ephemeral_5m_input_tokens: 6 },
  };
  const advisor = {
    type: "advisor_message",
    model: "claude-opus-5-6",
    input_tokens: 3,
    output_tokens: 2,
  };
  async function* stream() {
    yield {
      type: "message_start",
      message: {
        role: "assistant",
        usage: {
          input_tokens: 20,
          cache_read_input_tokens: 11,
          cache_creation_input_tokens: 8,
          cache_creation: { ephemeral_1h_input_tokens: 8 },
          iterations: [compaction],
        },
      },
    };
    yield {
      type: "message_delta",
      usage: { output_tokens: 5, iterations: [compaction, advisor] },
    };
    yield { type: "message_delta", usage: { output_tokens: 7 } };
  }
  const client = clientReturning(stream());
  const response = await client.beta.messages.create({
    messages: [],
    stream: true,
  });
  for await (const _ of response) {
    // Consume the stream so its span completes.
  }

  const [span] = await backgroundLogger.drain();
  expect(span).toMatchObject({
    metrics: {
      prompt_tokens: 149,
      prompt_cached_tokens: 15,
      prompt_cache_creation_5m_tokens: 6,
      prompt_cache_creation_1h_tokens: 8,
      completion_tokens: 17,
      tokens: 166,
      advisor_tokens: 5,
    },
    metadata: { advisor_usage: [{ model: "claude-opus-5-6", tokens: 5 }] },
  });
});

it("retains each advisor model across tool runner turns and counts the last turn once", async () => {
  const turns = ["first", "second"].map((model, index) => ({
    role: "assistant",
    content: [],
    usage: {
      input_tokens: 5,
      output_tokens: 3,
      iterations: [
        {
          type: "advisor_message",
          model,
          input_tokens: 7 + index,
          output_tokens: 2,
        },
        { type: "compaction", input_tokens: 10, output_tokens: 1 },
      ],
    },
  }));
  const messages = {
    create: async () => turns[0],
    toolRunner: (_params: unknown) => ({
      async *[Symbol.asyncIterator]() {
        yield* turns;
      },
      done: async () => turns[1],
    }),
  };
  const client = wrapAnthropic({ messages, beta: { messages } });
  const runner = client.beta.messages.toolRunner({ messages: [], tools: [] });
  for await (const _ of runner) {
    // The last yielded message is also returned by done().
  }
  const [span] = await backgroundLogger.drain();
  expect(span).toMatchObject({
    metrics: {
      prompt_tokens: 30,
      completion_tokens: 8,
      tokens: 38,
      advisor_tokens: 19,
    },
    metadata: {
      advisor_usage: [
        { model: "first", tokens: 9 },
        { model: "second", tokens: 10 },
      ],
    },
  });
});
