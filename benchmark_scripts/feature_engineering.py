import numpy as np
from sklearn.preprocessing import LabelEncoder


def get_target_column(level='subfamily'):
    return 'Family' if level == 'family' else 'Subfamily'


def build_domain_vocab(df):
    all_domains = set()
    for domains_list in df['Domains']:
        for domain in domains_list:
            all_domains.add(domain[0])
    return {acc: idx for idx, acc in enumerate(sorted(all_domains))}


def fit_label_encoder(df, level='subfamily'):
    label_encoder = LabelEncoder()
    label_encoder.fit(df[get_target_column(level)])
    return label_encoder


def build_raw_feature_matrix(df, domain_vocab, max_domains=50):
    features_list = []

    for _, row in df.iterrows():
        domains = sorted(row['Domains'], key=lambda x: x[1])

        domain_presence = np.zeros(len(domain_vocab))
        domain_positions = np.zeros((len(domain_vocab), 2))
        domain_scores = np.zeros(len(domain_vocab))
        ordered_domains = []

        for domain in domains:
            domain_acc, start_pos, end_pos, score = domain
            if domain_acc in domain_vocab:
                domain_idx = domain_vocab[domain_acc]
                domain_presence[domain_idx] = 1
                domain_positions[domain_idx] = [
                    start_pos / row['Length'],
                    end_pos / row['Length'],
                ]
                domain_scores[domain_idx] = -np.log10(max(score, 1e-300))
                ordered_domains.append(domain_idx)

        separator_features = []
        for sep in row['separator']:
            _, start_pos, end_pos = sep
            start_norm = start_pos / row['Length']
            end_norm = end_pos / row['Length']
            length_norm = end_norm - start_norm
            separator_features.extend([start_norm, end_norm, length_norm])

        separator_features = (separator_features + [0] * 60)[:60]

        order_features = np.zeros(max_domains)
        for i, domain_idx in enumerate(ordered_domains[:max_domains]):
            order_features[i] = domain_idx

        domain_count = len(domains) / max_domains

        final_features = np.concatenate([
            domain_presence,
            domain_positions.flatten(),
            domain_scores,
            np.array(separator_features),
            order_features,
            [domain_count],
        ])
        features_list.append(final_features)

    return np.array(features_list, dtype=np.float32)


def fit_feature_scaler(X_train):
    feature_mean = X_train.mean(axis=0)
    feature_std = X_train.std(axis=0)
    feature_std[feature_std == 0] = 1
    return feature_mean, feature_std


def apply_feature_scaler(X, feature_stats):
    feature_mean, feature_std = feature_stats
    return (X - feature_mean) / feature_std


def encode_labels(df, label_encoder, level='subfamily'):
    return label_encoder.transform(df[get_target_column(level)])


def build_features(df, level='subfamily', max_domains=50):
    """
    Backward-compatible helper for the single full-dataset transform path.
    """
    label_encoder = fit_label_encoder(df, level)
    domain_vocab = build_domain_vocab(df)
    raw_X = build_raw_feature_matrix(df, domain_vocab, max_domains=max_domains)
    feature_stats = fit_feature_scaler(raw_X)
    X = apply_feature_scaler(raw_X, feature_stats)
    y = encode_labels(df, label_encoder, level)
    return X, y, label_encoder, domain_vocab, feature_stats
