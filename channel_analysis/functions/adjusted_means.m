% Compute period-specific adjusted channel means after removing fixed covariate
% effects and participant random intercepts.
%
% Inputs:  Y (session x channel), D (design table)
% Outputs: M (4 x channel adjusted means)

function M = adjusted_means(Y, D)
M = zeros(4, size(Y, 2));
parfor ch = 1:size(Y, 2)
    tbl = D;
    tbl.y = Y(:, ch);
    fit = fitlme(tbl, 'y ~ period + hu + geno + sex + age + (1|subject)');
    X = designMatrix(fit, 'Fixed');
    beta = fixedEffects(fit);
    cols = startsWith(fit.CoefficientNames, {'hu', 'geno', 'sex', 'age'}); % nuisance covariates
    u = fitted(fit, 'Conditional', true) - fitted(fit, 'Conditional', false); % participant random intercept
    adjusted = tbl.y - X(:, cols) * beta(cols) - u;
    M(:, ch) = accumarray(double(tbl.period), adjusted, [4, 1], @mean);
end
end
