% Compare the distant period against one comparison period using channel-level
% cluster-based permutation testing with participant-level wild bootstrap sign flips.
%
% Inputs:  Y (session x channel), D (design table), a (distant mask), adj (graph),
%          nPerm (permutations), alpha (cluster-forming threshold)
% Outputs: clusters (struct array with idx, mass, p, direction)

function clusters = cluster_test(Y, D, a, adj, nPerm, alpha)
R = zeros(size(Y));
parfor ch = 1:size(Y, 2)
    tbl = D;
    tbl.y = Y(:, ch);
    fit = fitlme(tbl, 'y ~ 1 + hu + geno + sex + age + (1|subject)');
    R(:, ch) = residuals(fit, 'Conditional', true);
end
[~, p, ~, stats] = ttest2(R(a, :), R(~a, :));
[mass, members, dirs] = find_clusters(stats.tstat(:), p(:), alpha, adj);
clusters = struct('idx', {}, 'mass', {}, 'p', {}, 'direction', {});
if isempty(mass); return; end

[subjects, ~, id] = unique(D.subject);
signs = 2 * randi([0, 1], nPerm, numel(subjects)) - 1;
maxMass = zeros(nPerm, 1);
parfor i = 1:nPerm
    Rb = R .* signs(i, id)';
    [~, pb, ~, sb] = ttest2(Rb(a, :), Rb(~a, :));
    m = find_clusters(sb.tstat(:), pb(:), alpha, adj);
    maxMass(i) = max([0, abs(m)]);
end

for k = 1:numel(mass)
    clusters(k).idx = members{k};
    clusters(k).mass = mass(k);
    clusters(k).p = (sum(maxMass >= abs(mass(k))) + 1) / (nPerm + 1);
    if dirs(k) < 0
        clusters(k).direction = 'increase';
    else
        clusters(k).direction = 'decrease';
    end
end
end
