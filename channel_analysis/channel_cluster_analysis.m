% Fit channel-level linear mixed-effects models and run wild-bootstrap cluster tests
% across all five frequency bands for the full sample and no-study-intervention subset.
% Writes results/clusters_period.csv, results/clusters_baseline.csv, results/table_s2.csv,
% and adjusted scalp maps in work/ for make_fig3.m.
clear; clc; close all;

%% paths and parameters
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here, 'functions'));
file = fullfile(root, 'data', 'EEG_Features_Win30_Ovl15_Channel.h5');
work_dir = fullfile(root, 'work');
res_dir = fullfile(root, 'results');
if ~isfolder(work_dir); mkdir(work_dir); end
if ~isfolder(res_dir); mkdir(res_dir); end

bands = {'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma'};
periods = {'Distant', 'Pre-crisis', 'During crisis', 'Post-crisis'};
metrics = {'BP', 'WPLI', 'MF'};
stats = {'mean', 'std'};
fields = {'band_power', 'wPLI_degree', 'median_freq'};
n_perm = 10000;
alpha = 0.05;

%% load channel features and covariates
n = double(h5read(file, '/info/n_recordings'));
channels = cellstr(split(string(h5read(file, '/info/ch_labels')), '|'));
nc = numel(channels);
subject = strings(n, 1);
period = strings(n, 1);
cov = zeros(n, 4); % hydroxyurea, genotype, sex, age
baseline = false(n, 1);
for j = 1:3
    X.([metrics{j} '_mean']) = zeros(n, 5, nc);
    X.([metrics{j} '_std']) = zeros(n, 5, nc);
end
for i = 1:n
    getField = @(key) h5read(file, sprintf('/recordings/r%04d/%s', i, key));
    subject(i) = extractBefore(string(getField('name')), '_');
    period(i) = getField('period');
    baseline(i) = getField('baseline');
    cov(i, :) = [double(getField('hydroxyurea')), double(getField('genotype')), ...
                 double(getField('sex')), double(getField('age'))];
    for j = 1:3
        data = getField(fields{j});
        X.([metrics{j} '_mean'])(i, :, :) = mean(data, 3, 'omitnan');
        X.([metrics{j} '_std'])(i, :, :) = std(data, 0, 3, 'omitnan');
    end
end
X.BP_mean = log10(X.BP_mean);
X.BP_std = log10(X.BP_std);

[~, level] = ismember(period, lower(string(periods)));
age = cov(:, 4) - mean(cov(:, 4));
design = table(categorical(subject), categorical(cov(:, 1)), categorical(cov(:, 2)), ...
    categorical(cov(:, 3)), age, categorical(level), 'VariableNames', ...
    {'subject', 'hu', 'geno', 'sex', 'age', 'period'});

%% channel montage and spatial adjacency
load(fullfile(here, 'Channel_locs.mat'), 'Channel_locs');
loc = Channel_locs(1:nc);
assert(isequal({loc.labels}', channels), 'Channel order differs from the montage.');
edgesXY = edges(delaunayTriangulation([loc.X]', [loc.Y]'));
adj = graph(edgesXY(:, 1), edgesXY(:, 2));

%% channel-level cluster analysis
pairs = {'BP', 'Delta'; 'BP', 'Gamma'; 'WPLI', 'Delta'; 'MF', 'Beta'; ...
         'MF', 'Gamma'; 'BP', 'Beta'; 'WPLI', 'Beta'; 'WPLI', 'Gamma'; 'MF', 'Delta'; ...
         'BP', 'Theta'; 'BP', 'Alpha'; 'WPLI', 'Theta'; 'WPLI', 'Alpha'; 'MF', 'Theta'; 'MF', 'Alpha'};
names = {'analysis', 'feature', 'band', 'level', 'reference', 'direction', ...
         'n_channels', 'mass', 'p', 'channels', 'channel_index'};
cohorts = {'main', 'clusters_period.csv'; 'baseline', 'clusters_baseline.csv'};

for k = 1:size(cohorts, 1)
    tag = cohorts{k, 1};
    use = strcmp(tag, 'main') | baseline;
    D = design(use, :);
    lev = level(use);
    fprintf('%s: %d sessions, %d participants\n', tag, height(D), numel(unique(D.subject)));
    rng(0, 'twister');
    rows = cell(0, numel(names));
    maps = containers.Map();
    for j = 1:size(pairs, 1)
        band = pairs{j, 2};
        for s = 1:2
            feature = [pairs{j, 1} '_' stats{s}];
            Y = squeeze(X.(feature)(use, strcmp(bands, band), :));
            maps([feature '|' band]) = adjusted_means(Y, D);
            for g = 2:4
                idx = lev == 1 | lev == g;
                clusters = cluster_test(Y(idx, :), D(idx, :), lev(idx) == 1, adj, n_perm, alpha);
                for c = 1:numel(clusters)
                    cl = clusters(c);
                    rows(end + 1, :) = {'period', feature, band, periods{g}, periods{1}, ...
                        cl.direction, numel(cl.idx), cl.mass, cl.p, strjoin(channels(cl.idx), ' '), ...
                        mat2str(cl.idx(:)')};
                end
            end
        end
        fprintf('%s %s complete\n', pairs{j, 1}, band);
    end
    T = cell2table(rows, 'VariableNames', names);
    writetable(T, fullfile(res_dir, cohorts{k, 2}));
    save(fullfile(work_dir, ['maps_' tag '.mat']), 'maps', 'nc');

    if strcmp(tag, 'main')
        s2 = cell(numel(metrics) * numel(bands) * 2, 5);
        r = 0;
        for m = 1:numel(metrics)
            for b = 1:numel(bands)
                for s = 1:2
                    r = r + 1;
                    feature = [metrics{m} '_' stats{s}];
                    s2(r, 1:2) = {feature, bands{b}};
                    for g = 2:4
                        sub = T(strcmp(T.feature, feature) & strcmp(T.band, bands{b}) & strcmp(T.level, periods{g}), :);
                        if isempty(sub)
                            s2{r, g + 1} = '-';
                        else
                            [p_min, idx_min] = min(sub.p);
                            if p_min < 0.001
                                lbl = '<0.001';
                            elseif strcmp(sprintf('%.3f', p_min), '0.050')
                                lbl = sprintf('%.4f', p_min);
                            else
                                lbl = sprintf('%.3f', p_min);
                            end
                            s2{r, g + 1} = sprintf('%s (%d)', lbl, sub.n_channels(idx_min));
                        end
                    end
                end
            end
        end
        writetable(cell2table(s2, 'VariableNames', [{'feature', 'band'}, periods(2:4)]), ...
            fullfile(res_dir, 'table_s2.csv'));
    end
end
