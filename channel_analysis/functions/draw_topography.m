% Draw covariate-adjusted scalp maps in a 4-row (clinical periods) x 2N-column
% (Mean, Std per feature-band) layout using EEGLAB topoplot.
%
% Inputs: panels (N x 2 cell of metric, band), maps (containers.Map),
%         T (cluster table), periods (1 x 4 period names), loc (EEGLAB chanlocs),
%         alpha (cluster significance threshold), fname (output path stem)

function draw_topography(panels, maps, T, periods, loc, alpha, fname)
T = T(T.p < alpha, :);
markers = {'o', 'd', 's', '^', 'p', 'v'};
metric_title = struct('BP', 'Band power', 'WPLI', 'wPLI', 'MF', 'Median frequency');
nd = char(8211);
band_hz = struct('Delta', ['1' nd '4 Hz'], 'Theta', ['4' nd '7 Hz'], ...
    'Alpha', ['7' nd '13 Hz'], 'Beta', ['13' nd '30 Hz'], 'Gamma', ['30' nd '59 Hz']);
unit_label = struct('BP', 'log_{10} BP', 'WPLI', 'wPLI degree', 'MF', 'MF (Hz)');
stats = {'mean', 'std'};
stat_titles = {'Mean', 'Std'};
row_labels = {'Distant', 'Pre-crisis', {'During', 'crisis'}, 'Post-crisis'};

% Electrode 2D coordinates matching EEGLAB topoplot (plotrad = headrad = 0.55)
plotrad = 0.55;
[~, ~, th, rd] = readlocs(loc);
[ey, ex] = pol2cart(deg2rad(th), rd * (0.5 / plotrad));

% Reserve vertical space under each row for stacked significant-cluster p-values
n_panels = size(panels, 1);
max_cl = zeros(1, 4);
for k = 1:n_panels
    for s = 1:2
        fn = [panels{k, 1} '_' stats{s}];
        for gi = 2:4
            cnt = nnz(strcmp(T.feature, fn) & strcmp(T.band, panels{k, 2}) & strcmp(T.level, periods{gi}));
            max_cl(gi) = max(max_cl(gi), cnt);
        end
    end
end

W = 7.50; left_m = 0.66; right_m = 0.07; gap_panel = 0.13; gap_sub = 0.02;
mw = (W - left_m - right_m - (n_panels - 1) * gap_panel - n_panels * gap_sub) / (2 * n_panels);
row_gap = 0.11 + max_cl * 0.115;
row_gap(max_cl == 0) = 0.13;
y_bot = zeros(1, 4);
y_bot(4) = 0.37 + row_gap(4);
for gi = 3:-1:1
    y_bot(gi) = y_bot(gi + 1) + mw + row_gap(gi);
end
H = y_bot(1) + mw + 0.58;

fig = figure('Units', 'inches', 'Position', [0.5 0.5 W H], 'Color', 'w', 'Visible', 'off');
bg = axes('Parent', fig, 'Units', 'normalized', 'Position', [0 0 1 1], ...
    'XLim', [0 W], 'YLim', [0 H], 'Visible', 'off');
hold(bg, 'on');

for k = 1:(n_panels - 1)
    x_div = left_m + k * (2 * mw + gap_sub) + (k - 0.5) * gap_panel;
    plot(bg, [x_div x_div], [0.10 H - 0.07], 'Color', [0.86 0.86 0.86], 'LineWidth', 0.6);
end
for gi = 1:4
    text(bg, left_m - 0.08, y_bot(gi) + mw / 2, row_labels{gi}, 'FontName', 'Arial', ...
        'FontSize', 7.4, 'FontWeight', 'bold', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle');
end

for k = 1:n_panels
    metric = panels{k, 1}; band = panels{k, 2};
    x_panel = left_m + (k - 1) * (2 * mw + gap_sub + gap_panel);
    x_center = x_panel + mw + gap_sub / 2;

    text(bg, x_panel - 0.01, H - 0.05, char('A' + k - 1), 'FontName', 'Arial', 'FontSize', 10.5, ...
        'FontWeight', 'bold', 'HorizontalAlignment', 'left', 'VerticalAlignment', 'top');
    text(bg, x_center + 0.04, H - 0.06, {metric_title.(metric), sprintf('(%s, %s)', band, band_hz.(band))}, ...
        'FontName', 'Arial', 'FontSize', 7.3, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'top');
    text(bg, x_center, 0.09, unit_label.(metric), 'FontName', 'Arial', 'FontSize', 6.5, ...
        'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');

    for s = 1:2
        fn = [metric '_' stats{s}];
        M = maps([fn '|' band]);
        cx = prctile(M(:), [5 95]);
        x_col = x_panel + (s - 1) * (mw + gap_sub);
        text(bg, x_col + mw / 2, H - 0.49, stat_titles{s}, 'FontName', 'Arial', ...
            'FontSize', 6.9, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');

        for gi = 1:4
            ax = axes('Parent', fig, 'Units', 'inches', 'Position', [x_col, y_bot(gi), mw, mw]);
            topoplot(M(gi, :)', loc, 'style', 'map', 'electrodes', 'off', ...
                'plotrad', plotrad, 'headrad', plotrad, 'maplimits', cx, ...
                'gridscale', 161, 'shading', 'flat', 'verbose', 'off');
            colormap(ax, 'jet');
            clim(ax, cx);
            set(findobj(ax, 'Type', 'line'), 'LineWidth', 0.85);

            sel = strcmp(T.feature, fn) & strcmp(T.band, band) & strcmp(T.level, periods{gi});
            Ts = sortrows(T(sel, :), 'p');
            cl_idx = cellfun(@(c) str2double(regexp(c, '\d+', 'match')), Ts.channel_index, 'UniformOutput', false);
            in_cluster = false(1, numel(ex));
            in_cluster([cl_idx{:}]) = true;

            hold(ax, 'on');
            plot3(ax, ex(~in_cluster), ey(~in_cluster), 3 * ones(1, nnz(~in_cluster)), '.', ...
                'Color', [0.45 0.45 0.45], 'MarkerSize', 4, 'Clipping', 'off');
            for c = 1:height(Ts)
                idx = cl_idx{c};
                mk = markers{mod(c - 1, numel(markers)) + 1};
                plot3(ax, ex(idx), ey(idx), 3 * ones(1, numel(idx)), mk, 'Color', 'w', ...
                    'MarkerFaceColor', 'k', 'MarkerSize', 3.6, 'LineWidth', 0.6, 'Clipping', 'off');

                pval = Ts.p(c);
                if pval < 0.001
                    p_txt = 'p < 0.001';
                elseif round(pval, 4) >= alpha
                    p_txt = sprintf('p = %.6f', pval);
                elseif round(pval, 3) >= alpha
                    p_txt = sprintf('p = %.4f', pval);
                else
                    p_txt = sprintf('p = %.3f', pval);
                end
                t_col = [0.80 0 0];
                if strcmp(Ts.direction{c}, 'decrease'); t_col = [0 0.20 0.80]; end

                y_pos = -0.66 - (c - 1) * 0.21;
                if height(Ts) == 1
                    fs_p = 6.1;
                    if numel(p_txt) > 9; fs_p = 5.4; end
                    text(ax, 0, y_pos, 3, p_txt, 'Color', t_col, 'FontName', 'Arial', ...
                        'FontSize', fs_p, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
                else
                    plot3(ax, -0.40, y_pos, 3, mk, 'Color', 'w', 'MarkerFaceColor', 'k', ...
                        'MarkerSize', 3.2, 'LineWidth', 0.5, 'Clipping', 'off');
                    text(ax, -0.30, y_pos, 3, p_txt, 'Color', t_col, 'FontName', 'Arial', ...
                        'FontSize', 5.8, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
                end
            end
            axis(ax, 'equal'); axis(ax, 'off');
            set(ax, 'XLim', [-0.56 0.56], 'YLim', [-0.56 0.56], 'Clipping', 'off');
        end

        cb = colorbar(ax, 'southoutside');
        cb.Units = 'inches';
        cb.Position = [x_col + 0.08 * mw, 0.31, 0.84 * mw, 0.075];
        ax.Position = [x_col, y_bot(4), mw, mw];
        cb.FontName = 'Arial'; cb.FontSize = 5.3; cb.LineWidth = 0.45; cb.TickDirection = 'out';
        if numel(cb.Ticks) > 2
            cb.Ticks = [cb.Ticks(1), cb.Ticks(end)];
        end
    end
end

exportgraphics(fig, [fname '.png'], 'Resolution', 600);
exportgraphics(fig, [fname '.pdf'], 'Resolution', 600);
close(fig);
end
