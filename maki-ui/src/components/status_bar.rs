use std::borrow::Cow;
use std::collections::VecDeque;
use std::env;
use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};
use std::time::{Duration, Instant};

use super::{RetryInfo, Status};

use crate::animation::spinner_frame;
use crate::theme;

use maki_config::StatusLine;
use maki_providers::{Effort, ThinkingConfig};
use notify::{Config, Error, Event, EventKindMask, RecommendedWatcher, RecursiveMode, Watcher};
use ratatui::Frame;
use ratatui::layout::Rect;
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::Paragraph;
use tracing::warn;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::repaint::{Cadence, Dirty};

const TRUNCATE_PREFIX: &str = "..";
const FAST_LABEL: &str = " [fast]";
const WORKFLOW_LABEL: &str = " [workflow]";
const RESTRICTED_LABEL: &str = " [restricted]";
const YOLO_LABEL: &str = "[YOLO]";
/// Four ascending blocks, lit up to the thinking level. Off leaves them all
/// dim, which reads as an empty meter rather than a missing one.
const THINKING_BARS: [&str; 4] = ["▁", "▂", "▃", "▄"];
const CACHE_HIT_GLYPH: char = '\u{21bb}';

pub struct UsageStats {
    /// The whole session's bill, drawn next to the focused chat's own once
    /// subagents make the two differ.
    pub global_cost: Option<f64>,
    pub context_size: u32,
    pub cost: Option<f64>,
    /// What this chat's turns would have cost at the provider's published list
    /// price, shown next to `cost` only when the model is subsidised.
    pub list_cost: Option<f64>,
    /// Name of the subscription covering the bill (e.g. `"Max"`). `None`
    /// on every non-subsidised model, which keeps the list-price figure hidden.
    pub subsidy_source: Option<Arc<str>>,
    pub context_window: u32,
    pub show_global: bool,
    /// Share of this session's input tokens that were served from the cache.
    pub cache_hit: Option<f32>,
}

/// Everything on the bar that moves with the clock. The view draws from it and
/// the cadence asks for frames from it, so a spinner can't freeze and an idle
/// bar can't keep painting.
pub struct Motion<'a> {
    pub working: bool,
    pub restoring: bool,
    pub retry: Option<&'a RetryInfo>,
}

pub struct StatusBarContext<'a> {
    pub status: &'a Status,
    pub motion: Motion<'a>,
    pub mode_label: Cow<'static, str>,
    pub mode_style: Style,
    pub model_id: &'a str,
    pub thinking: ThinkingConfig,
    pub stats: UsageStats,
    pub auto_scroll: bool,
    pub chat_name: Option<&'a str>,
    pub fast: bool,
    pub workflow: bool,
    /// The folder has a trust question nobody answered with a yes. Sourced from
    /// the question, not from `!is_trusted()`, which is true in every folder
    /// with no `.maki` at all.
    pub restricted: bool,
    pub yolo: bool,
    pub plugin_segments: Vec<(String, String)>,
    pub line: StatusLine,
}

pub struct StatusBar {
    flash: Option<(String, Instant)>,
    /// Messages waiting for the line, oldest first.
    queued: VecDeque<String>,
    started_at: Instant,
    cwd_branch: String,
    pub flash_duration: Duration,
    branch_update_rx: Option<Receiver<()>>,
    /// Nobody reads this. It is here so it dies with the bar, and dropping it
    /// stops notify's event thread and closes the inotify fd. Every session
    /// builds its own bar, so a watcher that outlives it leaks a thread.
    _branch_watcher: Option<RecommendedWatcher>,
}

impl StatusBar {
    pub fn new(flash_duration: Duration) -> Self {
        let (branch_update_rx, branch_watcher) = watch_branch().unzip();
        Self {
            flash: None,
            queued: VecDeque::new(),
            started_at: Instant::now(),
            cwd_branch: cwd_branch_label(),
            flash_duration,
            branch_update_rx,
            _branch_watcher: branch_watcher,
        }
    }

    /// Shows {msg} now, replacing whatever was showing. It answers something
    /// the user just did, and they want the latest state, not the one before.
    pub fn flash(&mut self, msg: String) {
        self.flash = Some((msg, Instant::now()));
    }

    /// Shows {msg} once the line is free, behind anything already waiting.
    /// Startup warnings come in a batch, and [`Self::flash`] would keep only
    /// the last of them.
    pub fn queue_flash(&mut self, msg: String) {
        if self.flash.is_some() {
            self.queued.push_back(msg);
            return;
        }
        self.flash = Some((msg, Instant::now()));
    }

    #[cfg(test)]
    pub fn flash_text(&self) -> Option<&str> {
        self.flash.as_ref().map(|(s, _)| s.as_str())
    }

    pub fn refresh_cwd(&mut self) {
        self.cwd_branch = cwd_branch_label();
        (self.branch_update_rx, self._branch_watcher) = watch_branch().unzip();
    }

    pub fn poll_branch_update(&mut self) -> Dirty {
        let Some(rx) = &self.branch_update_rx else {
            return Dirty::NO;
        };
        if rx.try_iter().next().is_none() {
            return Dirty::NO;
        }
        let branch = cwd_branch_label();
        let changed = branch != self.cwd_branch;
        self.cwd_branch = branch;
        Dirty::from(changed)
    }

    /// Takes down what is showing and hands the line to the next waiting
    /// message. The queue is kept on purpose: a turn ending makes a hint like
    /// "press esc again" stale, but not a startup warning nobody read yet.
    pub fn clear_flash(&mut self) {
        self.show_next();
    }

    pub fn clear_expired_hint(&mut self) -> Dirty {
        if self
            .flash
            .as_ref()
            .is_none_or(|(_, t)| t.elapsed() < self.flash_duration)
        {
            return Dirty::NO;
        }
        self.show_next();
        Dirty::YES
    }

    /// The one way a message leaves the line, so none can leave it without
    /// handing it to the next.
    fn show_next(&mut self) {
        self.flash = self.queued.pop_front().map(|msg| (msg, Instant::now()));
    }

    /// A queue claims frames too. Startup fills it and then the UI sits idle,
    /// so without frames the next message would never get its turn.
    pub fn cadence(&self, motion: &Motion) -> Cadence {
        Cadence::when(
            motion.working || motion.restoring || motion.retry.is_some() || !self.queued.is_empty(),
            Cadence::SPINNER,
        )
    }

    pub fn view(&self, frame: &mut Frame, area: Rect, ctx: &StatusBarContext) {
        let theme = theme::current();
        let mut left_spans = Vec::new();

        if let Some(name) = ctx.chat_name {
            left_spans.push(Span::styled(format!("[{name}]"), theme.status_dim));
        }

        if ctx.motion.working {
            let ch = spinner_frame(self.started_at.elapsed().as_millis());
            left_spans.push(Span::styled(
                format!(" {ch}"),
                theme.status_spinner.unwrap_or(theme.spinner),
            ));
        }

        if ctx.motion.restoring {
            let ch = spinner_frame(self.started_at.elapsed().as_millis());
            left_spans.push(Span::styled(format!(" {ch}"), theme.status_notice));
        }

        if ctx.line.mode {
            left_spans.push(Span::styled(format!(" {}", ctx.mode_label), ctx.mode_style));
        }

        if ctx.line.thinking {
            left_spans.push(Span::raw(" "));
            let bars = thinking_bars(ctx.thinking);
            for (i, glyph) in THINKING_BARS.iter().enumerate() {
                let style = if (i as u8) < bars {
                    theme.status_thinking
                } else {
                    theme.status_dim
                };
                left_spans.push(Span::styled(*glyph, style));
            }
        }

        // Where the model goes if it is shown: after the thinking meter.
        let model_at = left_spans.len();

        let mut notice_spans = Vec::new();

        if !ctx.auto_scroll {
            notice_spans.push(Span::styled(" auto-scroll paused", theme.status_dim));
        }

        if let Some(retry) = ctx.motion.retry {
            notice_spans.push(Span::styled(
                format!(" {}", retry.message),
                theme.status_retry_error,
            ));
            // A fresh API key, or a smaller ask, waits for nothing. With no
            // countdown to run, a frozen "in 0s" would only look stuck, so the
            // banner just stands until the next attempt says something.
            let secs = retry
                .deadline
                .saturating_duration_since(Instant::now())
                .as_secs();
            let countdown = if secs > 0 {
                format!(" in {secs}s")
            } else {
                String::new()
            };
            notice_spans.push(Span::styled(
                format!(" · retrying{countdown} (#{})", retry.attempt),
                theme.status_retry_info,
            ));
        }

        if let Some((msg, _)) = &self.flash {
            notice_spans.push(Span::styled(format!(" {msg}"), theme.status_notice));
        }

        // An error takes the whole bar over. The label saying the agent
        // approves everything has to survive that, so it is built out here
        // and placed with the folder at the right edge.
        let yolo_span = ctx
            .yolo
            .then(|| Span::styled(YOLO_LABEL, theme.status_yolo));

        let mut right_spans = Vec::new();

        match ctx.status {
            Status::Error { message: e, .. } => {
                left_spans.push(Span::styled(format!(" {e}"), theme.error));
            }
            _ => {
                if ctx.line.context {
                    right_spans.push(Span::styled(
                        format!(
                            " {}/{}",
                            compact_tokens(ctx.stats.context_size),
                            compact_tokens(ctx.stats.context_window)
                        ),
                        theme.status_context,
                    ));
                }

                if ctx.line.cache
                    && let Some(hit) = ctx.stats.cache_hit
                {
                    right_spans.push(Span::styled(
                        format!(" {CACHE_HIT_GLYPH} {hit:.1}%"),
                        theme.status_cache,
                    ));
                }

                if ctx.line.cost {
                    match (
                        ctx.stats.cost,
                        ctx.stats.list_cost,
                        &ctx.stats.subsidy_source,
                    ) {
                        (Some(cost), Some(list), Some(source)) if list > 0.0 => {
                            right_spans
                                .push(Span::styled(format!(" ${cost:.2}"), theme.status_cost));
                            right_spans.push(Span::styled(
                                format!(" (~${list:.2} {source})"),
                                theme.status_cost,
                            ));
                        }
                        (Some(cost), _, _) => right_spans
                            .push(Span::styled(format!(" ${cost:.2}"), theme.status_cost)),
                        (None, _, _) => {}
                    }

                    if let Some(global) = ctx.stats.global_cost.filter(|_| ctx.stats.show_global) {
                        right_spans.push(Span::styled(
                            format!(" \u{03a3}${global:.2}"),
                            theme.status_cost,
                        ));
                    }
                }

                for (label, shown) in [
                    (FAST_LABEL, ctx.fast),
                    (WORKFLOW_LABEL, ctx.workflow),
                    (RESTRICTED_LABEL, ctx.restricted),
                ] {
                    if shown {
                        right_spans.push(Span::styled(label, theme.status_badge));
                    }
                }
                for (text, style) in &ctx.plugin_segments {
                    right_spans.push(Span::styled(
                        format!(" [{text}]"),
                        theme::style_by_name(style),
                    ));
                }
            }
        }

        left_spans.extend(right_spans);

        // One flowing line: tab, mode, meter, model, numbers and badges, then
        // a single gap before the notices and the folder cluster. The model
        // and the folder shrink to keep that gap, so a long one can never push
        // the cost off the bar.
        let width = area.width as usize;
        let fixed = left_spans.iter().map(Span::width).sum::<usize>();
        let model_space = usize::from(ctx.line.model as u8);
        let yolo_width = yolo_span.as_ref().map_or(0, |s| s.width());
        let notice_width = notice_spans.iter().map(Span::width).sum::<usize>();
        let gap = usize::from((ctx.line.cwd || ctx.yolo || !notice_spans.is_empty()) as u8);
        let available = width.saturating_sub(fixed + model_space + yolo_width + notice_width + gap);
        let model_budget = match (ctx.line.model, ctx.line.cwd) {
            (true, true) => available / 2,
            (true, false) => available,
            _ => 0,
        };
        let cwd_budget = match (ctx.line.cwd, ctx.line.model) {
            (true, true) => available - model_budget,
            (true, false) => available,
            _ => 0,
        };

        if ctx.line.model {
            let model = truncate_tail(ctx.model_id, model_budget);
            left_spans.insert(
                model_at,
                Span::styled(format!(" {model}"), theme.status_model),
            );
        }

        // The folder keeps the notices and the `[YOLO]` badge glued to its
        // left, so the gap lands before the cluster and none of them can drift
        // to the other side.
        let cwd = ctx
            .line
            .cwd
            .then(|| truncate_tail(&self.cwd_branch, cwd_budget).into_owned());
        let cluster_width = notice_width + yolo_width + cwd.as_ref().map_or(0, |c| c.width());
        if cluster_width > 0 {
            let used = left_spans.iter().map(Span::width).sum::<usize>();
            let pad = width.saturating_sub(used + cluster_width).max(1);
            left_spans.push(Span::raw(" ".repeat(pad)));
        }
        left_spans.extend(notice_spans);
        if let Some(yolo) = yolo_span {
            left_spans.push(yolo);
        }
        if let Some(cwd) = cwd {
            left_spans.push(Span::styled(cwd, theme.status_cwd));
        }

        frame.render_widget(Paragraph::new(Line::from(left_spans)), area);
    }
}

/// The thinking level as filled bars out of [`THINKING_BARS`].
fn thinking_bars(thinking: ThinkingConfig) -> u8 {
    match thinking {
        ThinkingConfig::Off => 0,
        // The model picks its own depth, so the meter sits in the middle.
        ThinkingConfig::Adaptive => 2,
        ThinkingConfig::Effort(effort) => match effort {
            Effort::Minimal | Effort::Low => 1,
            Effort::Medium => 2,
            Effort::High => 3,
            Effort::XHigh | Effort::Max => THINKING_BARS.len() as u8,
        },
        // An explicit token budget asks for at least as much as max effort.
        ThinkingConfig::Budget(_) => THINKING_BARS.len() as u8,
    }
}

/// Token counts without decimals: 999, 223k, 1m. Truncating rather than
/// rounding keeps a window at 999k from claiming a million it does not have.
fn compact_tokens(tokens: u32) -> String {
    match tokens {
        t if t >= 1_000_000 => format!("{}m", t / 1_000_000),
        t if t >= 1_000 => format!("{}k", t / 1_000),
        t => t.to_string(),
    }
}

fn truncate_tail(s: &str, max_width: usize) -> Cow<'_, str> {
    if s.width() <= max_width {
        return Cow::Borrowed(s);
    }
    let budget = max_width.saturating_sub(TRUNCATE_PREFIX.width());
    let mut used = 0;
    let mut start = s.len();
    for (i, c) in s.char_indices().rev() {
        let w = c.width().unwrap_or(0);
        if used + w > budget {
            break;
        }
        used += w;
        start = i;
    }
    Cow::Owned(format!("{TRUNCATE_PREFIX}{}", &s[start..]))
}

fn collapse_home(path: &str) -> String {
    let Some(home) = maki_storage::paths::home() else {
        return path.to_string();
    };
    collapse_home_with(path, &home.to_string_lossy())
}

fn collapse_home_with(path: &str, home: &str) -> String {
    path.strip_prefix(home)
        .map(|rest| format!("~{rest}"))
        .unwrap_or_else(|| path.to_string())
}

/// The folder alone, so the bar does not spend its right edge on a path the
/// user already knows. The branch follows when there is one.
fn cwd_branch_label() -> String {
    let cwd = env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".into());
    let name = Path::new(&cwd)
        .file_name()
        .map_or_else(|| collapse_home(&cwd), |n| n.to_string_lossy().into_owned());
    match detect_branch(&cwd) {
        Some(branch) => format!("{name}:{branch}"),
        None => name,
    }
}

fn detect_branch(cwd: &str) -> Option<String> {
    let head = std::fs::read_to_string(find_git_dir(Path::new(cwd))?.join("HEAD")).ok()?;
    let head = head.trim();
    head.strip_prefix("ref: refs/heads/")
        .map(str::to_string)
        .or_else(|| Some(head.get(..7)?.to_string()))
}

fn find_git_dir(cwd: &Path) -> Option<std::path::PathBuf> {
    let mut dir = cwd;
    loop {
        let git = dir.join(".git");
        if git.is_dir() {
            return Some(git);
        }
        if let Ok(contents) = std::fs::read_to_string(&git) {
            let path = contents.trim().strip_prefix("gitdir: ")?.trim_start();
            let path = Path::new(path);
            return Some(if path.is_absolute() {
                path.to_path_buf()
            } else {
                dir.join(path)
            });
        }
        dir = dir.parent()?;
    }
}

/// Access events are left out. Reading `HEAD` is one, so a watcher that
/// took them would wake the poll that reads it, and that read would wake
/// it again, every tick for as long as the app runs.
fn watch_branch() -> Option<(Receiver<()>, RecommendedWatcher)> {
    let cwd = env::current_dir().ok()?;
    let git_dir = find_git_dir(&cwd)?;
    let (tx, rx) = sync_channel(1);
    let on_event = move |res: Result<Event, _>| {
        if res.is_ok_and(|e| e.paths.iter().any(|p| p.ends_with("HEAD"))) {
            let _ = tx.try_send(());
        }
    };
    let config = Config::default().with_event_kinds(EventKindMask::CORE);
    let unavailable = |e: &Error| {
        warn!(error = %e, git_dir = %git_dir.display(), "git branch watcher unavailable");
    };
    let mut watcher = RecommendedWatcher::new(on_event, config)
        .inspect_err(unavailable)
        .ok()?;
    watcher
        .watch(&git_dir, RecursiveMode::NonRecursive)
        .inspect_err(unavailable)
        .ok()?;
    Some((rx, watcher))
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::repaint::expect::QUIET;
    use tempfile::TempDir;
    use test_case::test_case;

    const FLASH_TTL: Duration = Duration::from_secs(3600);
    const FLASH_MSG: &str = "Copied";
    const EXPECT_FLASH: &str = "a queued message has to reach the bar";
    const EXPECT_EVERY_MESSAGE: &str = "every flashed message has to be shown, in order";
    const EXPECT_DRAINS: &str = "the bar has to end up empty";
    const EXPECT_IDLE: &str = "nothing waiting means no frames to claim";
    const EXPECT_TICKING: &str = "a waiting message has to claim the frames that advance it";
    const EXPECT_NEWEST: &str = "a flash answers the user's last action, not an earlier one";
    const STALE_BRANCH: &str = "/nowhere:gone";
    const LONG_CWD: &str = "~/projects/a/rather/deep/folder/for/this/repository:feature/branch";
    const LONG_FLASH: &str =
        "a plugin wrote part of this shell line: retype it yourself in a fresh input";
    const BAR_WIDTH: u16 = 120;
    const NARROW_WIDTH: u16 = 50;
    const MODEL_ID: &str = "test/test-model";
    const CONTEXT_SIZE: u32 = 12_000;
    const CHAT_COST: f64 = 0.25;
    const CHAT_COST_TEXT: &str = "$0.25";
    const SESSION_COST: f64 = 1.5;
    const SESSION_COST_TEXT: &str = "\u{03a3}$1.50";
    const SIGMA: char = '\u{03a3}';
    const RETRY_MESSAGE: &str = "rate limited";
    const RETRY_ATTEMPT: u32 = 2;
    const COUNTDOWN: &str = "retrying in";
    const STILL: Motion = Motion {
        working: false,
        restoring: false,
        retry: None,
    };
    /// Long enough that the countdown cannot lapse mid-render.
    const RETRY_DELAY: Duration = Duration::from_secs(600);

    fn render(global_cost: Option<f64>, show_global: bool, yolo: bool) -> String {
        render_status(&Status::Idle, global_cost, show_global, yolo)
    }

    fn render_status(
        status: &Status,
        global_cost: Option<f64>,
        show_global: bool,
        yolo: bool,
    ) -> String {
        draw(&context(status, global_cost, show_global, yolo))
    }

    fn draw(ctx: &StatusBarContext<'_>) -> String {
        draw_bar(&StatusBar::new(FLASH_TTL), ctx)
    }

    fn draw_bar(bar: &StatusBar, ctx: &StatusBarContext<'_>) -> String {
        draw_bar_at(bar, ctx, BAR_WIDTH)
    }

    fn draw_bar_at(bar: &StatusBar, ctx: &StatusBarContext<'_>, width: u16) -> String {
        let mut terminal =
            ratatui::Terminal::new(ratatui::backend::TestBackend::new(width, 1)).unwrap();
        terminal.draw(|f| bar.view(f, f.area(), ctx)).unwrap();
        crate::components::buffer_text(terminal.backend().buffer())
    }

    #[test]
    fn the_bar_flows_left_to_right_before_the_folder() {
        let mut ctx = context(&Status::Idle, None, false, true);
        ctx.stats.cache_hit = Some(99.7);

        let text = draw(&ctx);
        let mut last = 0;
        for piece in ["build", MODEL_ID, "12k/200k", "99.7%", "$0.25", "[YOLO]"] {
            let at = text
                .find(piece)
                .unwrap_or_else(|| panic!("{piece} missing: {text}"));
            assert!(at >= last, "{piece} is out of order: {text}");
            last = at;
        }
    }

    /// The tab name is the bar's first word, so a glance lands on the chat
    /// before anything else. The meter sits between the mode and the model
    /// because it qualifies the model, not the chat.
    #[test]
    fn the_tab_opens_the_bar_and_the_meter_precedes_the_model() {
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.chat_name = Some("Main");
        ctx.thinking = ThinkingConfig::Effort(Effort::High);

        let text = draw(&ctx);
        let tab = text.find("[Main]").expect("tab missing");
        let mode = text.find("build").expect("mode missing");
        let meter = text.find(THINKING_BARS[0]).expect("meter missing");
        let model = text.find(MODEL_ID).expect("model missing");

        assert_eq!(tab, 0, "the tab has to open the bar: {text}");
        assert!(mode < meter && meter < model, "mode, meter, model: {text}");
    }

    /// Notices answer what just happened, so they belong at the right edge
    /// next to the folder and ahead of the badges that describe the session.
    #[test]
    fn notices_sit_at_the_right_edge_before_the_badges() {
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.cwd_branch = "maki:custom".into();
        bar.flash(FLASH_MSG.into());
        let mut ctx = context(&Status::Idle, None, false, true);
        ctx.auto_scroll = false;

        let text = draw_bar(&bar, &ctx);
        let mut last = 0;
        for piece in [
            CHAT_COST_TEXT,
            "auto-scroll paused",
            FLASH_MSG,
            YOLO_LABEL,
            "maki:custom",
        ] {
            let at = text
                .find(piece)
                .unwrap_or_else(|| panic!("{piece} missing: {text}"));
            assert!(at >= last, "{piece} is out of order: {text}");
            last = at;
        }
    }

    #[test]
    fn cost_survives_a_narrow_bar() {
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.stats.cache_hit = Some(99.7);

        let text = draw_bar_at(&StatusBar::new(FLASH_TTL), &ctx, NARROW_WIDTH);

        assert!(text.contains("12k/200k"), "{text}");
        assert!(text.contains("$0.25"), "{text}");
    }

    fn context<'a>(
        status: &'a Status,
        global_cost: Option<f64>,
        show_global: bool,
        yolo: bool,
    ) -> StatusBarContext<'a> {
        StatusBarContext {
            status,
            motion: STILL,
            mode_label: "build".into(),
            mode_style: Style::new(),
            model_id: MODEL_ID,
            thinking: ThinkingConfig::default(),
            stats: UsageStats {
                global_cost,
                context_size: CONTEXT_SIZE,
                cost: Some(CHAT_COST),
                list_cost: None,
                subsidy_source: None,
                context_window: crate::components::TEST_CONTEXT_WINDOW,
                show_global,
                cache_hit: None,
            },
            auto_scroll: true,
            chat_name: None,
            fast: false,
            workflow: false,
            restricted: false,
            yolo,
            plugin_segments: Vec::new(),
            line: StatusLine::DEFAULT,
        }
    }

    /// A restricted folder says so for the whole session: the startup card is
    /// long gone by the time the user wonders why their project config did
    /// nothing.
    #[test_case(true  => true  ; "a_restricted_folder_says_so")]
    #[test_case(false => false ; "a_trusted_folder_stays_quiet")]
    fn the_bar_advertises_restricted(restricted: bool) -> bool {
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.restricted = restricted;

        draw(&ctx).contains(RESTRICTED_LABEL.trim())
    }

    #[test]
    fn plugin_segments_render_with_their_style() {
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.plugin_segments = vec![("2 running".into(), "error".into())];

        let text = draw(&ctx);
        assert!(text.contains("[2 running]"), "{text}");
    }

    /// The sigma is the whole session's bill, and only the session can hand it
    /// over. Pricing the focused chat's counters instead (what the bar used to
    /// do) tells the user a paid session was free, or bills another chat's
    /// tokens at this model's rates. A lone chat has nothing extra to show.
    #[test_case(Some(SESSION_COST), true  => true  ; "subagents_add_the_session_total")]
    #[test_case(Some(SESSION_COST), false => false ; "single_chat_shows_its_own_cost_only")]
    #[test_case(None,               true  => false ; "unpriced_session_claims_nothing")]
    fn session_total_appears_only_when_there_is_one_to_show(
        global_cost: Option<f64>,
        show_global: bool,
    ) -> bool {
        let text = render(global_cost, show_global, false);
        assert_eq!(text.matches(CHAT_COST_TEXT).count(), 1, "{text}");
        let shown = text.matches(SESSION_COST_TEXT).count() == 1;
        assert_eq!(
            text.contains(SIGMA),
            shown,
            "a sigma carrying another number is a misrender: {text}"
        );
        shown
    }

    /// Yolo now outlives the process that turned it on, so the one-shot flash
    /// is no longer enough to tell the user their prompts are being skipped.
    #[test_case(true  => true  ; "a_bypassed_session_says_so")]
    #[test_case(false => false ; "a_prompting_session_stays_quiet")]
    fn the_bar_advertises_yolo(yolo: bool) -> bool {
        render(None, false, yolo).contains(YOLO_LABEL.trim())
    }

    #[test]
    fn the_yolo_badge_sits_on_the_folder() {
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.cwd_branch = "maki:custom".into();

        let text = draw_bar(&bar, &context(&Status::Idle, None, false, true));

        assert!(text.contains(&format!("{YOLO_LABEL}maki:custom")), "{text}");
    }

    #[test_case(ThinkingConfig::Off, 0 ; "off")]
    #[test_case(ThinkingConfig::Adaptive, 2 ; "adaptive")]
    #[test_case(ThinkingConfig::Effort(Effort::Minimal), 1 ; "minimal")]
    #[test_case(ThinkingConfig::Effort(Effort::Low), 1 ; "low")]
    #[test_case(ThinkingConfig::Effort(Effort::Medium), 2 ; "medium")]
    #[test_case(ThinkingConfig::Effort(Effort::High), 3 ; "high")]
    #[test_case(ThinkingConfig::Effort(Effort::XHigh), 4 ; "xhigh")]
    #[test_case(ThinkingConfig::Effort(Effort::Max), 4 ; "max")]
    #[test_case(ThinkingConfig::Budget(10_000), 4 ; "budget")]
    fn the_thinking_meter_lights_up_to_the_level(thinking: ThinkingConfig, expected: u8) {
        assert_eq!(thinking_bars(thinking), expected);
    }

    #[test]
    fn the_bar_shows_compact_context_and_the_cache_share() {
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.stats.cache_hit = Some(99.7);

        let text = draw(&ctx);

        assert!(text.contains("12k/200k"), "{text}");
        assert!(text.contains('\u{21bb}'), "{text}");
        assert!(text.contains("99.7%"), "{text}");
    }

    #[test]
    fn every_status_piece_can_be_hidden() {
        let mut ctx = context(&Status::Idle, None, true, false);
        ctx.stats.cache_hit = Some(99.7);
        ctx.line = StatusLine {
            mode: false,
            model: false,
            thinking: false,
            context: false,
            cache: false,
            cost: false,
            cwd: false,
        };

        let text = draw(&ctx);

        assert!(!text.contains("build"), "{text}");
        assert!(!text.contains(MODEL_ID), "{text}");
        assert!(!text.contains("12k/200k"), "{text}");
        assert!(!text.contains('\u{21bb}'), "{text}");
        assert!(!text.contains('$'), "{text}");
    }

    /// The path and the model are there all day, so a message answering
    /// what the user just did is read in full before them.
    #[test]
    fn a_flash_pushes_the_path_and_model_aside() {
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.cwd_branch = LONG_CWD.into();
        bar.flash(LONG_FLASH.into());

        let text = draw_bar(&bar, &context(&Status::Idle, None, false, false));

        assert!(text.contains(LONG_FLASH), "{text}");
    }

    #[test]
    fn an_error_does_not_hide_yolo() {
        let status = Status::Error {
            message: "something went wrong".into(),
            since: Instant::now(),
        };
        let text = render_status(&status, None, false, true);
        assert!(text.contains(YOLO_LABEL.trim()), "{text}");
    }

    #[test_case("/home/user/projects/app", "/home/user", "~/projects/app" ; "inside_home")]
    #[test_case("/tmp/other", "/home/user", "/tmp/other"                  ; "outside_home")]
    #[test_case("/home/user", "/home/user", "~"                           ; "exact_home")]
    fn collapse_home_cases(path: &str, home: &str, expected: &str) {
        assert_eq!(collapse_home_with(path, home), expected);
    }

    #[test_case("~/projects/maki:main", 30, "~/projects/maki:main" ; "fits_untouched")]
    #[test_case("~/projects/maki:main", 10, "..aki:main"           ; "ascii_tail")]
    #[test_case("~/文档/proj:分支", 8, "..j:分支"                  ; "cjk_path_and_branch")]
    #[test_case("release/🚀-v2", 6, "..-v2"                        ; "emoji_branch")]
    #[test_case("abc", 2, ".."                                     ; "prefix_only")]
    #[test_case("", 0, ""                                          ; "empty")]
    fn truncate_tail_cases(input: &str, max_width: usize, expected: &str) {
        assert_eq!(truncate_tail(input, max_width), expected);
    }

    fn tmp_with_head(content: Option<&str>) -> (TempDir, String) {
        let dir = TempDir::new().unwrap();
        if let Some(head) = content {
            let git = dir.path().join(".git");
            fs::create_dir(&git).unwrap();
            fs::write(git.join("HEAD"), head).unwrap();
        }
        let path = dir.path().to_string_lossy().into_owned();
        (dir, path)
    }

    #[test]
    fn detect_branch_from_worktree() {
        let dir = TempDir::new().unwrap();
        let wt_head = dir.path().join("main/.git/worktrees/wt");
        fs::create_dir_all(&wt_head).unwrap();
        fs::write(dir.path().join("main/.git/HEAD"), "ref: refs/heads/main\n").unwrap();
        fs::write(wt_head.join("HEAD"), "ref: refs/heads/db/worktree-branch\n").unwrap();
        let wt = dir.path().join("wt");
        fs::create_dir(&wt).unwrap();
        fs::write(wt.join(".git"), format!("gitdir: {}\n", wt_head.display())).unwrap();
        assert_eq!(
            detect_branch(&wt.to_string_lossy()),
            Some("db/worktree-branch".to_string())
        );
    }

    #[test_case(Some("ref: refs/heads/feature/foo\n"), Some("feature/foo") ; "regular_ref")]
    #[test_case(Some("abc1234deadbeef\n"),            Some("abc1234")      ; "detached_head")]
    #[test_case(None,                                 None                 ; "no_git_dir")]
    fn detect_branch_cases(head: Option<&str>, expected: Option<&str>) {
        let (_dir, path) = tmp_with_head(head);
        assert_eq!(detect_branch(&path), expected.map(String::from));
    }

    #[test]
    fn detect_branch_from_subdirectory() {
        let (_dir, path) = tmp_with_head(Some("ref: refs/heads/main\n"));
        let sub = Path::new(&path).join("sub");
        fs::create_dir(&sub).unwrap();
        assert_eq!(
            detect_branch(&sub.to_string_lossy()),
            Some("main".to_string())
        );
    }

    /// Once the flash is gone nothing clears the debt, so only the tick that
    /// removes it may report a change, or the loop never settles. The two
    /// lifetimes stand in for time passing: rewinding an `Instant` by an hour
    /// panics on a machine that booted less than an hour ago.
    #[test_case(false, FLASH_TTL      => Dirty::NO  ; "no_flash")]
    #[test_case(true,  FLASH_TTL      => Dirty::NO  ; "flash_still_visible")]
    #[test_case(true,  Duration::ZERO => Dirty::YES ; "flash_expired")]
    fn clear_expired_hint_owes_the_frame_only_once(flashing: bool, ttl: Duration) -> Dirty {
        let mut bar = StatusBar::new(ttl);
        if flashing {
            bar.flash(FLASH_MSG.into());
        }

        let first = bar.clear_expired_hint();
        assert_eq!(bar.clear_expired_hint(), Dirty::NO, "{QUIET}");
        first
    }

    /// A toggle says what just happened, and the user is looking when it
    /// does. Queuing these would answer the press before last.
    #[test]
    fn flashing_replaces_what_is_showing() {
        let mut bar = StatusBar::new(FLASH_TTL);

        bar.flash("enabled".into());
        bar.flash("disabled".into());

        assert_eq!(bar.flash_text(), Some("disabled"), "{EXPECT_NEWEST}");
        assert_eq!(bar.cadence(&STILL), Cadence::IDLE, "{EXPECT_IDLE}");
    }

    #[test]
    fn every_queued_message_gets_its_turn() {
        let mut bar = StatusBar::new(Duration::ZERO);
        let msgs = ["first", "second", "third"];

        for msg in msgs {
            bar.queue_flash((*msg).into());
        }

        let mut seen = Vec::new();
        for _ in 0..msgs.len() {
            seen.push(bar.flash_text().expect(EXPECT_FLASH).to_owned());
            let _ = bar.clear_expired_hint();
        }

        assert_eq!(seen, msgs, "{EXPECT_EVERY_MESSAGE}");
        assert_eq!(bar.flash_text(), None, "{EXPECT_DRAINS}");
    }

    #[test]
    fn a_queue_claims_frames() {
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.queue_flash(FLASH_MSG.into());
        assert_eq!(bar.cadence(&STILL), Cadence::IDLE, "{EXPECT_IDLE}");

        bar.queue_flash(FLASH_MSG.into());

        assert_eq!(bar.cadence(&STILL), Cadence::SPINNER, "{EXPECT_TICKING}");
    }

    #[test]
    fn clearing_hands_the_line_to_what_is_waiting() {
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.queue_flash("first".into());
        bar.queue_flash("second".into());

        bar.clear_flash();
        assert_eq!(bar.flash_text(), Some("second"), "{EXPECT_EVERY_MESSAGE}");

        bar.clear_flash();
        assert_eq!(bar.flash_text(), None, "{EXPECT_DRAINS}");
        assert_eq!(bar.cadence(&STILL), Cadence::IDLE, "{EXPECT_IDLE}");
    }

    /// The watcher fires for any write near `.git/HEAD`, most of which leave
    /// the branch alone, so repainting on each one means a repaint per commit,
    /// stash and index refresh while a build touches the repo. Either way the
    /// poll has to leave the bounded channel empty, or the watcher's
    /// `try_send` drops the next real switch.
    #[test_case(false => Dirty::NO  ; "unchanged_branch")]
    #[test_case(true  => Dirty::YES ; "switched_branch")]
    fn poll_branch_update_reports_only_real_changes(stale: bool) -> Dirty {
        let label = cwd_branch_label();
        let (tx, rx) = sync_channel(1);
        let mut bar = StatusBar::new(FLASH_TTL);
        bar.cwd_branch = if stale {
            STALE_BRANCH.into()
        } else {
            label.clone()
        };
        bar.branch_update_rx = Some(rx);
        tx.send(()).unwrap();

        let dirty = bar.poll_branch_update();
        assert_eq!(bar.cwd_branch, label);
        assert!(
            tx.try_send(()).is_ok(),
            "a full channel makes the watcher drop the next switch"
        );
        dirty
    }

    /// A key rotation and a shrunk output budget both retry with no delay, so
    /// their banner has nothing to count down and must not freeze on "in 0s".
    #[test_case(Duration::ZERO => false ; "an_instant_retry_has_no_countdown")]
    #[test_case(RETRY_DELAY    => true  ; "a_delayed_retry_counts_down")]
    fn the_retry_banner_counts_down_only_when_there_is_a_wait(delay: Duration) -> bool {
        let retry = RetryInfo {
            attempt: RETRY_ATTEMPT,
            message: RETRY_MESSAGE.into(),
            deadline: Instant::now() + delay,
        };
        let mut ctx = context(&Status::Streaming, None, false, false);
        ctx.motion.retry = Some(&retry);

        let text = draw(&ctx);
        assert!(text.contains(RETRY_MESSAGE), "{text}");
        assert!(
            text.contains(&format!("(#{RETRY_ATTEMPT})")),
            "the attempt number survives either way: {text}"
        );
        text.contains(COUNTDOWN)
    }

    #[test_case(false, false ; "still")]
    #[test_case(true,  false ; "working")]
    #[test_case(false, true  ; "restoring")]
    fn a_spinner_is_drawn_exactly_while_the_bar_claims_frames(working: bool, restoring: bool) {
        let bar = StatusBar::new(FLASH_TTL);
        let still = context(&Status::Idle, None, false, false);
        let mut ctx = context(&Status::Idle, None, false, false);
        ctx.motion = Motion {
            working,
            restoring,
            retry: None,
        };
        let drawn = draw_bar(&bar, &ctx) != draw_bar(&bar, &still);
        let ticking = bar.cadence(&ctx.motion) == Cadence::SPINNER;
        let moving = working || restoring;
        assert_eq!((drawn, ticking), (moving, moving));
    }

    #[test]
    fn clear_flash_removes_flash() {
        let mut bar = StatusBar::new(Duration::from_secs(999));
        bar.flash("Copied".into());
        bar.clear_flash();
        assert!(bar.flash.is_none());
    }
}
