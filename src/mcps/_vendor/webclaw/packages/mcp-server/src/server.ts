/**
 * WebClaw MCP Server.
 *
 * Exposes browser interaction tools via MCP protocol (stdio transport).
 * Communicates with the Chrome Extension via WebSocket.
 */
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import type { RegisteredTool, ToolCallback } from '@modelcontextprotocol/sdk/server/mcp.js';
import { z } from 'zod';
import { ERROR_RECOVERY, OPERATION_TIMEOUTS, elementRefSchema, typeTextTimeoutMs } from 'webclaw-shared';
import type { BridgeChannel, BridgeMessage, BridgeMethod, ErrorCode } from 'webclaw-shared';
import { WebSocketClient } from './ws-client.js';

/** Format an error response with recovery suggestions */
/** Extra bridge time for a click or key press that waits on the navigation it triggers */
const TRIGGERED_NAVIGATION_MARGIN_MS = 6_000;

/**
 * Bridge timeout for type_text. Text with newlines or tabs gets the trusted
 * typing budget even without pressKeys: if the field rejects the inserted
 * value, the extension retypes it with real key presses.
 */
function typeTextTimeout(text: string, pressKeys: boolean): number | undefined {
  if (pressKeys) return typeTextTimeoutMs(text, true) + TRIGGERED_NAVIGATION_MARGIN_MS;
  return /[\n\t]/.test(text) ? typeTextTimeoutMs(text, true) : undefined;
}

/** Describe a navigation that a click or key press started, if any. */
function describeTriggeredNavigation(payload: unknown): string {
  const nav = payload as { navigated?: boolean; loaded?: boolean; url?: string; title?: string } | undefined;
  if (nav?.navigated !== true) return '';
  return nav.loaded === false
    ? `\nNavigation started to ${nav.url} but is still loading: call wait_for_navigation before the next snapshot.`
    : `\nNavigated to: ${nav.title}\nURL: ${nav.url}\nTake a new page_snapshot before the next action.`;
}

function formatErrorResponse(payload: unknown): {
  content: Array<{ type: 'text'; text: string }>;
  isError: true;
} {
  const errorObj = payload as { code?: string; message?: string };
  const code = errorObj?.code as ErrorCode | undefined;
  const message = errorObj?.message ?? JSON.stringify(payload);
  const recovery = code && ERROR_RECOVERY[code] ? `\nHint: ${ERROR_RECOVERY[code]}` : '';

  return {
    content: [{ type: 'text', text: `${message}${recovery}` }],
    isError: true,
  };
}

export function createWebClawServer(options: { wsClient: WebSocketClient }): McpServer {
  const server = new McpServer({
    name: 'webclaw',
    version: '0.11.0',
  }, { capabilities: { logging: {} } });

  const wsClient = options.wsClient;
  const tools: RegisteredTool[] = [];

  function registerTool<Args extends z.ZodRawShape>(
    name: string, description: string, schema: Args, callback: ToolCallback<Args>,
  ): void {
    tools.push(server.tool(name, description, schema, callback));
  }

  // --- Session tab auto-assignment ---
  // All callers share this stdio session. Never reuse a tab from a prior peer.
  let sessionTabId: number | null = null;

  /** Resolve tabId: user-specified > session tab > auto-create new tab */
  async function resolveTabId(token: BridgeChannel, requestedTabId?: number): Promise<number> {
    if (requestedTabId !== undefined) return requestedTabId;
    if (sessionTabId !== null) return sessionTabId;
    const response = await wsClient.request('newTab', {}, undefined, token);
    if (response.type === 'error') {
      throw new Error('Failed to create session tab');
    }
    const result = response.payload as { tabId: number };
    if (wsClient.connectionToken !== token) throw new Error('WebClaw extension disconnected');
    sessionTabId = result.tabId;
    return sessionTabId;
  }

  /**
   * Send a request using the session tab, with TAB_NOT_FOUND recovery.
   * If the session tab was closed externally, auto-creates a new one and retries.
   */
  async function requestWithSessionTab(
    method: BridgeMethod,
    params: Record<string, unknown>,
    requestedTabId?: number,
    timeoutMs?: number
  ): Promise<BridgeMessage> {
    const token = wsClient.connectionToken;
    if (!token) throw new Error('WebClaw extension is not connected');
    const resolvedTabId = await resolveTabId(token, requestedTabId);
    const send = (tabId: number) => wsClient.request(method, { ...params, tabId }, timeoutMs, token);
    const response = await send(resolvedTabId);

    if (
      response.type === 'error' &&
      requestedTabId === undefined &&
      wsClient.connectionToken === token
    ) {
      const errorObj = response.payload as { code?: string };
      if (errorObj?.code === 'TAB_NOT_FOUND') {
        if (sessionTabId === resolvedTabId) sessionTabId = null;
        const newTabId = await resolveTabId(token);
        return send(newTabId);
      }
    }

    return response;
  }

  // --- Tool: navigate_to ---
  registerTool(
    'navigate_to',
    'Navigate the browser to a URL and wait for the page to load and render',
    {
      url: z.string().url().describe('The URL to navigate to'),
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
    },
    async ({ url, tabId }) => {
      const response = await requestWithSessionTab('navigate', { url }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { url: string; title: string; tabId: number };
      return {
        content: [{ type: 'text', text: `Navigated to: ${result.title}\nURL: ${result.url}\nTab: ${result.tabId}` }],
      };
    }
  );

  // --- Tool: page_snapshot ---
  registerTool(
    'page_snapshot',
    'Get a compact accessibility tree snapshot of the current page with @ref labels for interactive elements. '
    + 'For large pages (e.g., search results, feeds), use interactiveOnly: true or focusRegion to reduce token usage.',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
      focusRegion: z.string().optional().describe('Focus on a specific landmark region (e.g., "main", "nav", "header", "footer", "sidebar", "complementary", "banner", "contentinfo")'),
      interactiveOnly: z.boolean().optional().describe('Only include interactive elements (buttons, links, inputs) and their structural ancestors. Useful for large pages where you need to find clickable elements without token overflow.'),
    },
    async ({ tabId, focusRegion, interactiveOnly }) => {
      const response = await requestWithSessionTab('snapshot', { focusRegion, interactiveOnly }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { text: string; snapshotId: string; url: string; title: string };
      return {
        content: [{
          type: 'text',
          text: `Page: ${result.title}\nURL: ${result.url}\nSnapshot ID: ${result.snapshotId}\n\n${result.text}`,
        }],
      };
    }
  );

  // --- Tool: click ---
  registerTool(
    'click',
    'Click an element identified by its @ref from the latest page snapshot. ' +
      'If the click starts a page navigation, waits for it to load and reports the new URL.',
    {
      ref: elementRefSchema,
      snapshotId: z.string().min(1).describe('Value of the "Snapshot ID:" line at the top of the page_snapshot output that the ref came from'),
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ ref, snapshotId, tabId }) => {
      const response = await requestWithSessionTab(
        'click',
        { ref, snapshotId },
        tabId,
        OPERATION_TIMEOUTS.click + TRIGGERED_NAVIGATION_MARGIN_MS
      );
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      return {
        content: [{ type: 'text', text: `Clicked ${ref}` + describeTriggeredNavigation(response.payload) }],
      };
    }
  );

  // --- Tool: hover ---
  registerTool(
    'hover',
    'Hover over an element to trigger mouseover events and reveal hidden UI (e.g., dropdown menus, tooltips)',
    {
      ref: elementRefSchema,
      snapshotId: z.string().min(1).describe('Value of the "Snapshot ID:" line at the top of the page_snapshot output that the ref came from'),
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ ref, snapshotId, tabId }) => {
      const response = await requestWithSessionTab('hover', { ref, snapshotId }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      return {
        content: [{ type: 'text', text: `Hovered over ${ref}. Take a new page_snapshot to see revealed elements.` }],
      };
    }
  );

  // --- Tool: type_text ---
  registerTool(
    'type_text',
    'Type text into an input element identified by its @ref. ' +
      'By default the text is inserted as the value, including any newlines or tabs. ' +
      'Set pressKeys to send "\\n" as Enter, "\\t" as Tab and, on chip/tag inputs, "," as the Comma key ' +
      'as real key presses (for chip/tag editors, date pickers or submitting a field). ' +
      'Enter may submit a form or send a chat message.',
    {
      ref: elementRefSchema,
      text: z.string().describe('Text to type'),
      snapshotId: z.string().min(1).describe('Value of the "Snapshot ID:" line at the top of the page_snapshot output that the ref came from'),
      clearFirst: z.boolean().optional().describe('Clear existing text before typing (default: true)'),
      pressKeys: z.boolean().optional().describe(
        'Send "\\n" as Enter, "\\t" as Tab and, on chip/tag inputs, "," as the Comma key ' +
          'as trusted key presses (default: false). Enter can submit forms or send chat messages; ' +
          'leave this off to insert multi-line text as is.'
      ),
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ ref, text, snapshotId, clearFirst, pressKeys, tabId }) => {
      const response = await requestWithSessionTab('typeText', {
        ref,
        text,
        snapshotId,
        clearFirst,
        pressKeys,
      }, tabId, typeTextTimeout(text, pressKeys === true));
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      // Set when trusted key presses were unavailable and synthetic events were used
      const warning = (response.payload as { warning?: string } | undefined)?.warning;
      return {
        content: [{
          type: 'text',
          text: `Typed "${text}" into ${ref}` + (warning ? `\nWarning: ${warning}` : '') +
            describeTriggeredNavigation(response.payload),
        }],
      };
    }
  );

  // --- Tool: select_option ---
  registerTool(
    'select_option',
    'Select an option in a dropdown/select element by its @ref',
    {
      ref: elementRefSchema,
      value: z.string().describe('Option value or text to select'),
      snapshotId: z.string().min(1).describe('Value of the "Snapshot ID:" line at the top of the page_snapshot output that the ref came from'),
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ ref, value, snapshotId, tabId }) => {
      const response = await requestWithSessionTab('selectOption', {
        ref,
        value,
        snapshotId,
      }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      return {
        content: [{ type: 'text', text: `Selected "${value}" in ${ref}` }],
      };
    }
  );

  // --- Tool: list_webmcp_tools ---
  registerTool(
    'list_webmcp_tools',
    'List all WebMCP tools registered by the current page (native WebMCP only)',
    {
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ tabId }) => {
      const response = await requestWithSessionTab('listWebMCPTools', {}, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const MAX_LIST_TOOLS_OUTPUT_CHARS = 8000;
      const result = response.payload as { tools?: Array<{ name: string; description: string; source: string; inputSchema: unknown }> };
      const tools = result.tools ?? [];

      if (tools.length === 0) {
        return {
          content: [{ type: 'text', text: 'No native WebMCP on this page.' }],
        };
      }

      const sorted = tools;

      let toolList = '';
      let shownCount = 0;
      for (const t of sorted) {
        const line = `- ${t.name} [${t.source}]: ${t.description}\n  inputSchema: ${JSON.stringify(t.inputSchema ?? { type: 'object' })}\n`;
        if (toolList.length + line.length > MAX_LIST_TOOLS_OUTPUT_CHARS && shownCount > 0) {
          toolList += `\n... and ${sorted.length - shownCount} more tools (output truncated)`;
          break;
        }
        toolList += line;
        shownCount++;
      }

      return {
        content: [{
          type: 'text',
          text: `Found ${tools.length} tools:\n${toolList}`,
        }],
      };
    }
  );

  // --- Tool: invoke_webmcp_tool ---
  registerTool(
    'invoke_webmcp_tool',
    'Invoke a WebMCP tool declared by the current page',
    {
      toolName: z.string().min(1).describe('Name of the WebMCP tool to invoke'),
      args: z.record(z.string(), z.unknown()).optional().describe('Arguments to pass to the tool'),
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ toolName, args, tabId }) => {
      const response = await requestWithSessionTab('invokeWebMCPTool', {
        toolName,
        args,
      }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { success: boolean; result?: unknown; error?: string };
      if (!result.success) {
        return {
          content: [{ type: 'text', text: `Tool execution failed: ${result.error}` }],
          isError: true,
        };
      }
      return {
        content: [{ type: 'text', text: JSON.stringify(result.result, null, 2) }],
      };
    }
  );

  // --- Tool: screenshot ---
  registerTool(
    'screenshot',
    'Capture a screenshot of the current visible tab',
    {
      tabId: z.number().int().optional().describe('Target tab ID'),
    },
    async ({ tabId }) => {
      const response = await requestWithSessionTab('screenshot', {}, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { dataUrl: string; tabId: number };
      // Extract base64 data from data URL
      const base64 = result.dataUrl.replace(/^data:image\/png;base64,/, '');

      return {
        content: [{
          type: 'image',
          data: base64,
          mimeType: 'image/png',
        }],
      };
    }
  );

  // --- Tool: new_tab ---
  registerTool(
    'new_tab',
    'Open a new browser tab',
    {
      url: z.string().url().optional().describe('URL to open (defaults to new tab page)'),
    },
    async ({ url }) => {
      const response = await wsClient.request('newTab', { url });
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { tabId: number; url: string; title: string };
      return {
        content: [{
          type: 'text',
          text: `Opened new tab (${result.tabId})${result.url ? `\nURL: ${result.url}` : ''}${result.title ? `\nTitle: ${result.title}` : ''}`,
        }],
      };
    }
  );

  // --- Tool: list_tabs ---
  registerTool(
    'list_tabs',
    'List all open browser tabs',
    {},
    async () => {
      const response = await wsClient.request('listTabs', {});
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as {
        tabs: Array<{ tabId: number; url: string; title: string; active: boolean }>;
      };
      const tabList = result.tabs
        .map((t) => `${t.active ? '* ' : '  '}[${t.tabId}] ${t.title ?? '(no title)'} - ${t.url ?? '(no url)'}`)
        .join('\n');
      return {
        content: [{
          type: 'text',
          text: `${result.tabs.length} tabs:\n${tabList}`,
        }],
      };
    }
  );

  // --- Tool: switch_tab ---
  registerTool(
    'switch_tab',
    'Switch to a specific browser tab',
    {
      tabId: z.number().int().describe('Tab ID to switch to'),
    },
    async ({ tabId }) => {
      const response = await wsClient.request('switchTab', { tabId });
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { tabId: number; url: string; title: string };
      return {
        content: [{
          type: 'text',
          text: `Switched to tab ${result.tabId}: ${result.title}\nURL: ${result.url}`,
        }],
      };
    }
  );

  // --- Tool: close_tab ---
  registerTool(
    'close_tab',
    'Close a browser tab',
    {
      tabId: z.number().int().describe('Tab ID to close'),
    },
    async ({ tabId }) => {
      const response = await wsClient.request('closeTab', { tabId });
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      return {
        content: [{ type: 'text', text: `Closed tab ${tabId}` }],
      };
    }
  );

  // --- Tool: go_back ---
  registerTool(
    'go_back',
    'Navigate back in browser history',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
    },
    async ({ tabId }) => {
      const response = await requestWithSessionTab('goBack', {}, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { url: string; title: string; tabId: number };
      return {
        content: [{ type: 'text', text: `Went back to: ${result.title}\nURL: ${result.url}` }],
      };
    }
  );

  // --- Tool: go_forward ---
  registerTool(
    'go_forward',
    'Navigate forward in browser history',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
    },
    async ({ tabId }) => {
      const response = await requestWithSessionTab('goForward', {}, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { url: string; title: string; tabId: number };
      return {
        content: [{ type: 'text', text: `Went forward to: ${result.title}\nURL: ${result.url}` }],
      };
    }
  );

  // --- Tool: reload ---
  registerTool(
    'reload',
    'Reload the current page',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
      bypassCache: z.boolean().optional().describe('Bypass browser cache (default: false)'),
    },
    async ({ tabId, bypassCache }) => {
      const response = await requestWithSessionTab('reload', { bypassCache }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { url: string; title: string; tabId: number };
      return {
        content: [{ type: 'text', text: `Reloaded: ${result.title}\nURL: ${result.url}` }],
      };
    }
  );

  // --- Tool: wait_for_navigation ---
  registerTool(
    'wait_for_navigation',
    'Wait for the current page to finish loading and rendering. Call it after an action that may navigate; ' +
      'it also waits briefly for a navigation that is about to start.',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
      timeoutMs: z.number().int().positive().optional().describe('Maximum wait time in milliseconds (default: 30000)'),
    },
    async ({ tabId, timeoutMs }) => {
      const loadTimeoutMs = timeoutMs ?? OPERATION_TIMEOUTS.waitForNavigation;
      const response = await requestWithSessionTab('waitForNavigation', { timeoutMs }, tabId, loadTimeoutMs + 2_000);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { url: string; title: string; tabId: number };
      return {
        content: [{ type: 'text', text: `Page loaded: ${result.title}\nURL: ${result.url}` }],
      };
    }
  );

  // --- Tool: scroll_page ---
  registerTool(
    'scroll_page',
    'Scroll the page or scroll to a specific element',
    {
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
      direction: z.enum(['up', 'down']).optional().describe('Scroll direction (default: down)'),
      amount: z.number().int().positive().optional().describe('Scroll amount in pixels (default: viewport height)'),
      ref: elementRefSchema.optional(),
      snapshotId: z.string().min(1).optional().describe('Value of the "Snapshot ID:" line at the top of the page_snapshot output that the ref came from (required when using ref)'),
    },
    async ({ tabId, direction, amount, ref, snapshotId }) => {
      const response = await requestWithSessionTab('scrollPage', {
        direction,
        amount,
        ref,
        snapshotId,
      }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      if (ref) {
        return {
          content: [{ type: 'text', text: `Scrolled to element ${ref}` }],
        };
      }
      return {
        content: [{ type: 'text', text: `Scrolled ${direction ?? 'down'}` }],
      };
    }
  );

  // --- Tool: handle_dialog ---
  registerTool(
    'handle_dialog',
    'Handle a native browser dialog (alert/confirm/prompt). Use this when a dialog is blocking page interaction.',
    {
      action: z.enum(['accept', 'dismiss']).describe('Whether to accept or dismiss the dialog'),
      promptText: z.string().optional().describe('Text to enter in a prompt() dialog before accepting'),
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
    },
    async ({ action, promptText, tabId }) => {
      // Don't auto-create a session tab for handle_dialog — the dialog
      // lives on an existing tab.  Use: user-specified > session > omit
      // (extension falls back to the active tab when tabId is undefined).
      const resolvedTabId = tabId ?? sessionTabId ?? undefined;
      const response = await wsClient.request('handleDialog', {
        action,
        promptText,
        tabId: resolvedTabId,
      });
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as {
        dialogType?: string;
        message?: string;
        defaultPrompt?: string;
        handled: boolean;
      };
      if (!result.handled) {
        return {
          content: [{ type: 'text', text: 'No dialog was found on this tab.' }],
        };
      }
      let text = `Handled ${result.dialogType} dialog: ${action}`;
      if (result.message) {
        text += `\nMessage: ${result.message}`;
      }
      if (result.defaultPrompt) {
        text += `\nDefault prompt: ${result.defaultPrompt}`;
      }
      return {
        content: [{ type: 'text', text }],
      };
    }
  );

  // --- Tool: evaluate ---
  registerTool(
    'evaluate',
    'Evaluate a JavaScript expression in the page context and return the result. '
    + 'Useful for reading page state not available in the accessibility snapshot '
    + '(e.g., localStorage, cookies, JS variables, computed styles). '
    + 'Works on pages with a strict Content Security Policy (e.g., LinkedIn) because it runs through '
    + 'the Chrome debugger, so Chrome may show a "debugging this browser" banner. '
    + 'Top-level await is allowed.',
    {
      expression: z.string().min(1).describe(
        'JavaScript expression to evaluate in the page context. '
        + 'Examples: "document.title", "localStorage.getItem(\'key\')", '
        + '"(() => { return document.querySelectorAll(\'a\').length; })()"'
      ),
      tabId: z.number().int().optional().describe('Target tab ID (defaults to active tab)'),
    },
    async ({ expression, tabId }) => {
      const response = await requestWithSessionTab('evaluate', { expression }, tabId);
      if (response.type === 'error') {
        return formatErrorResponse(response.payload);
      }
      const result = response.payload as { result: string; type: string };
      return {
        content: [{ type: 'text', text: `[${result.type}] ${result.result}` }],
      };
    }
  );

  for (const tool of tools) tool.disable();
  wsClient.onConnectionChanged((connected) => {
    if (server.isConnected()) {
      void server.sendLoggingMessage({
        level: 'info',
        logger: 'webclaw.connection',
        data: connected ? 'connected' : 'disconnected',
      }).catch(() => {
        if (server.isConnected()) console.error('[WebClaw] Could not send connection status');
      });
    }
    sessionTabId = null;
    for (const tool of tools) {
      if (tool.enabled === connected) continue;
      if (connected) tool.enable();
      else tool.disable();
    }
  });
  return server;
}
