% Group spatially adjacent suprathreshold channels by sign and sum their t-statistics.
%
% Inputs:  t (channel t-statistics), p (two-sided p-values), ch_alpha, G_adj (adjacency graph)
% Outputs: masses, members (cell array of channel indices), dirs (+1 or -1)

function [masses, members, dirs] = find_clusters(t, p, ch_alpha, G_adj)
masses = [];
members = {};
dirs = [];
for sgn = [1, -1]
    idx = find(p < ch_alpha & sgn * t > 0);
    if isempty(idx); continue; end
    labels = conncomp(subgraph(G_adj, idx));
    for k = 1:max(labels)
        idx_k = idx(labels == k);
        masses(end + 1) = sum(t(idx_k));
        members{end + 1} = idx_k;
        dirs(end + 1) = sgn;
    end
end
end
