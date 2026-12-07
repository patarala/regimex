# Regimex documentation

## Use the workspace

- [Sign in and manage access](access.md)
- [Analyze an experiment and compare results](usage.md)
- [Prepare training data, fit a model and publish it](training.md)
- [Find a model’s scores and interpret its evaluation](quality.md)
- [Generate exports or submit work from a terminal](cli.md)

## Integrate a simulator

Start with the [simulator integration guide](integration.md) for the upload
contract and delegated access. The [JSON schema](../schemas/experiment-v2.schema.json)
defines the export fields. The [API guide](api.md) covers request examples,
status polling and downloads. A running service also exposes its schema at
`/docs`.

## Deploy and operate

- [Start a single-host installation](deployment.md) or [distribute workers across hosts](multi-host.md)
- [Upgrade an installation across versions](changes.md)
- [Back up, restore and clean up storage](storage.md)
- [Run load tests](load-testing.md) and [interpret worker timings](analysis-timings.md)

## Develop Regimex

- [Architecture and code map](architecture.md)
- [Models, features and interval semantics](models.md)
- [Local development and checks](development.md)
- [Build and verify a release](releasing.md)
