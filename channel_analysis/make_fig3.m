% Draw Figure 3 (full sample) and Supplementary Figure S3 (no-study-intervention subset)
% from channel maps in work/ and cluster tables in results/ using EEGLAB topoplot.
clear; clc; close all;

here = fileparts(mfilename('fullpath'));
root = fileparts(here);
addpath(fullfile(here, 'functions'));

work_dir = fullfile(root, 'work');
res_dir = fullfile(root, 'results');
fig_dir = fullfile(root, 'figures');
if ~isfolder(fig_dir); mkdir(fig_dir); end

periods = {'Distant', 'Pre-crisis', 'During crisis', 'Post-crisis'};
metrics = {'BP', 'WPLI', 'MF'};
bands = {'Delta', 'Theta', 'Alpha', 'Beta', 'Gamma'};
alpha = 0.05;

load(fullfile(here, 'Channel_locs.mat'), 'Channel_locs');
opts = detectImportOptions(fullfile(res_dir, 'clusters_period.csv'), 'TextType', 'char');
opts = setvartype(opts, 'channel_index', 'char');
T_main = readtable(fullfile(res_dir, 'clusters_period.csv'), opts);
T_bl = readtable(fullfile(res_dir, 'clusters_baseline.csv'), opts);
S_main = load(fullfile(work_dir, 'maps_main.mat'), 'maps', 'nc');
S_bl = load(fullfile(work_dir, 'maps_baseline.mat'), 'maps');
loc = Channel_locs(1:S_main.nc);

sig_panels = {};
for m = 1:numel(metrics)
    for b = 1:numel(bands)
        if any(startsWith(T_main.feature, [metrics{m} '_']) & strcmp(T_main.band, bands{b}) & T_main.p < alpha)
            sig_panels(end + 1, :) = {metrics{m}, bands{b}};
        end
    end
end

draw_topography(sig_panels, S_main.maps, T_main, periods, loc, alpha, fullfile(fig_dir, 'Figure3'));
draw_topography(sig_panels, S_bl.maps, T_bl, periods, loc, alpha, fullfile(fig_dir, 'FigS3_baseline_topography'));
