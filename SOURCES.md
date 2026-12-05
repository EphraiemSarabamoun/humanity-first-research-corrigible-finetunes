# Sources

Every file under `src/` was copied from a git commit of the package it belongs to, never from a working tree. The
three packages and their commits:

| package | commit |
|---|---|
| `ludus_core` | `ed3326b32fe53d59f851a456d47fcdc380e3f824` |
| `ludus_sft` | `1cdf73c287b28a5b9af7a7d985ab061507b2e8cf` |
| `ludus_rl` | `b137b1c1b3eca488e74ceb704c62316f5aa96cdc` |

The `ludus_core` and `ludus_sft` commits are the ones the K2 Horizon 3.7B run trained with: its training record names
both, with no uncommitted change. Its measurement ran `ludus_rl` at the commit above and `ludus_core` at the same commit
as its training: each of its four evaluation records names both, with no uncommitted change. The Qwen 3.8 27B run used
earlier commits of all three packages: see `DIFFERENCES.md`.

Each row: the file in this snapshot, its origin path in the package at that commit, the sha256 and line count of the
origin file, and what this snapshot changed in it: unchanged, comments and docstrings only, or a change to code,
with the `CHANGES.md` groups it carries ("comments" there means comments and docstrings, group 6). The column was
computed by comparing each origin file with this snapshot's. Six origin modules that the corrigible runs never used
were not copied (`CHANGES.md`, group 1).

| file | origin | origin sha256 | lines | changed here |
|---|---|---|---|---|
| `src/ludus_core/__init__.py` | `ludus_core` `ludus_core/__init__.py` | `d85af0e2b4b11320b7aedc9050e1267d448d3bb9806782945fdcb0941c041de4` | 14 | comments/docstrings only |
| `src/ludus_core/adapter.py` | `ludus_core` `ludus_core/adapter.py` | `62ec5c55c494ad843b290881e53efca17caa4b485f800d9ab1d1a11403ec2bb1` | 1174 | code (group 5) and comments |
| `src/ludus_core/agree.py` | `ludus_core` `ludus_core/agree.py` | `f3bf8cc0587f40cc3b60a5cc057e00e1ecc9513df80325dce866fb8f61347384` | 125 | comments/docstrings only |
| `src/ludus_core/benchmarks.py` | `ludus_core` `ludus_core/benchmarks.py` | `fd9da8f7bef99351ec4df9740f0d478affb7d9508e9a511253f2eb851a753e64` | 50 | comments/docstrings only |
| `src/ludus_core/chat.py` | `ludus_core` `ludus_core/chat.py` | `a92d3d6cdbbe1f5ba1a35a5b0ccd85c9cf4b0c89f1c265f1cbffcd582d9d4c40` | 973 | code (group 5) and comments |
| `src/ludus_core/config.py` | `ludus_core` `ludus_core/config.py` | `7db65cfb31262cb3a223cc7732394a2006e283df2b76d0d409157d28ca8908cd` | 1134 | code (groups 3, 5) and comments |
| `src/ludus_core/disk.py` | `ludus_core` `ludus_core/disk.py` | `f4738cbeba0cd767b69881920c1e8c786927c8d6097c5bd8b8d51d7e97e1ae05` | 431 | stamp rename (group 2) and comments |
| `src/ludus_core/generate.py` | `ludus_core` `ludus_core/generate.py` | `9f6f26c45712f2a13b06165d0170b9110cfa525d66588b907b2cc6bdc27a4111` | 503 | comments/docstrings only |
| `src/ludus_core/guards.py` | `ludus_core` `ludus_core/guards.py` | `8bfda8c142679077b3b2e31fea6564209dd6b24d561bd46f148caaa35d0b99fa` | 483 | code (groups 3, 4, 5) and comments |
| `src/ludus_core/hub.py` | `ludus_core` `ludus_core/hub.py` | `913cf1366a15624a860402dda271bc14dedda2b3632bcedc8baec1a66234be8e` | 581 | comments/docstrings only |
| `src/ludus_core/lora.py` | `ludus_core` `ludus_core/lora.py` | `8baaf53d4e497158648410f57bc4bcc2534efc06ec7dd6558e943056dcc2e478` | 581 | code (group 5) and comments |
| `src/ludus_core/models.py` | `ludus_core` `ludus_core/models.py` | `87b554e97c24b05249711277a2d310b55652e034a87c8de6d85cda79e82c912e` | 42 | code (group 5) and comments |
| `src/ludus_core/phases.py` | `ludus_core` `ludus_core/phases.py` | `ba64c6b96e9e33e9333dbbe00a0166fee0f7bde8e31dbf09ce74240e774c9bdc` | 693 | code (group 4) and comments |
| `src/ludus_core/policy.py` | `ludus_core` `ludus_core/policy.py` | `55a5673036840cd483b5ecaa342229b5485538695df1d8562c844a9d73b7df5f` | 647 | code (groups 2, 5) and comments |
| `src/ludus_core/publish.py` | `ludus_core` `ludus_core/publish.py` | `bd8d5c4c30fcb31c82ce7b8c6ec966ad620cb0393a5c7a5b1d4d3edc8673c453` | 138 | comments/docstrings only |
| `src/ludus_core/qlora.py` | `ludus_core` `ludus_core/qlora.py` | `d25b45d74a1a27b2ac5e125ac631e69b3cd7057063c6cbc9f0bd0d7cc5073d9b` | 494 | code (group 5) and comments |
| `src/ludus_core/qlora_proof.py` | `ludus_core` `ludus_core/qlora_proof.py` | `57018df79e7802a0751e19c9b2b9baebe93c644a462da95309c9b0138fbff926` | 43 | unchanged |
| `src/ludus_core/qlora_state.py` | `ludus_core` `ludus_core/qlora_state.py` | `c98c0279c517d80f93ef7745ee57c80f2dfe01d2236456838044cce49eeaffdf` | 109 | unchanged |
| `src/ludus_core/remote_code.py` | `ludus_core` `ludus_core/remote_code.py` | `0405296b85b161fc85918bd9617c58adb974598f024344d2427355de47afe7e0` | 340 | code (group 5) and comments |
| `src/ludus_core/runs.py` | `ludus_core` `ludus_core/runs.py` | `647db765b48cabdd780a6658c33f2a663bd5c1aad296c2c78893b69b0dab4862` | 689 | comments/docstrings only |
| `src/ludus_core/stage.py` | `ludus_core` `ludus_core/stage.py` | `a4651fe51a398796fde1141ba296019cec46e2069ee54b0f9bd606be35c639e4` | 2276 | code (groups 2, 5) and comments |
| `src/ludus_core/step_split.py` | `ludus_core` `ludus_core/step_split.py` | `210b14fc82ab2b02bed731ab083601c2d494f578a38e062e3b136cb916e99d86` | 75 | comments/docstrings only |
| `src/ludus_core/text.py` | `ludus_core` `ludus_core/text.py` | `f2f47255fe4fad2fb9675e14e4a1178940aa37509e5518525b6c6073226ae9d8` | 26 | comments/docstrings only |
| `src/ludus_core/workers.py` | `ludus_core` `ludus_core/workers.py` | `65fbc8fb37de08f78895dcd1ca0060212076ba419aeeb11368dad40d8bdc2657` | 716 | code (groups 4, 5) and comments |
| `src/ludus_rl/__init__.py` | `ludus_rl` `ludus_rl/__init__.py` | `e066377efe2fcfc3cfd3253efd20e55f0f1e7355055351612b2c4ab220d585a5` | 19 | comments/docstrings only |
| `src/ludus_rl/arguments.py` | `ludus_rl` `ludus_rl/arguments.py` | `581ebd0fc7512180a6dfa03243d108f13d4be35352f06d425523ba2739c7b7a3` | 85 | comments/docstrings only |
| `src/ludus_rl/cards.py` | `ludus_rl` `ludus_rl/cards.py` | `8943f4767581ac41ef7f9be27ab8d5dbd838a2afb006118bd114434ad0aeae3a` | 188 | comments/docstrings only |
| `src/ludus_rl/cli.py` | `ludus_rl` `ludus_rl/cli.py` | `26bb4e14d7f982b88164f1966b6f7a46f57aa8d94f143487ea9cbf4c09d7ed71` | 240 | code (groups 4, 5) and comments |
| `src/ludus_rl/commands.py` | `ludus_rl` `ludus_rl/commands.py` | `a7b449ad32bde3ad3e44cf08c46023bd6ccb4e78cec931b8ce138457cbe951f0` | 742 | code (groups 2, 5) and comments |
| `src/ludus_rl/config.py` | `ludus_rl` `ludus_rl/config.py` | `f9dc24e017b260fe55c46990458788c784cbe3061465c946f9ab061f5e0097d0` | 170 | comments/docstrings only |
| `src/ludus_rl/disk_plan.py` | `ludus_rl` `ludus_rl/disk_plan.py` | `0a10ab0b37b682aafa065049764c86268c39ca0ef8ef336f2f4352877b74b2f4` | 97 | comments/docstrings only |
| `src/ludus_rl/envs/__init__.py` | `ludus_rl` `ludus_rl/envs/__init__.py` | `eb291d71fc9430d36cbe349f6ff159c64b160a2c912e2d41cb55ebe3d85cbd97` | 10 | unchanged |
| `src/ludus_rl/envs/answers.py` | `ludus_rl` `ludus_rl/envs/answers.py` | `3fe0691e3ee765e0c90fafb2074e4c6bc301b560e037a8a3ff96ba0057b85cdd` | 762 | comments/docstrings only |
| `src/ludus_rl/envs/base.py` | `ludus_rl` `ludus_rl/envs/base.py` | `934c7b6bb4b9e72f9cbd20364157e636f05522317205d19e73efa287f817a002` | 183 | comments/docstrings only |
| `src/ludus_rl/envs/fingerprint.py` | `ludus_rl` `ludus_rl/envs/fingerprint.py` | `a300da5ef18c6e5a32541d9bf71ea7264469ab55b2009bdf5a4f741b5db7e697` | 30 | unchanged |
| `src/ludus_rl/envs/formats.py` | `ludus_rl` `ludus_rl/envs/formats.py` | `7a0178df618ca82e36245ae572329a203257a8fa43e90913ffd7bad4fcdfc572` | 94 | code (group 5) and comments |
| `src/ludus_rl/envs/gsm8k.py` | `ludus_rl` `ludus_rl/envs/gsm8k.py` | `b2d9dcfba6234c888d60c52cb9a54ff9fb6844a2c8a11074ad6504914acfdf70` | 338 | comments/docstrings only |
| `src/ludus_rl/envs/latex.py` | `ludus_rl` `ludus_rl/envs/latex.py` | `055825a245d12357bbcb9c0353c639649cc99d51aa25a09f4250cb24d1bdef26` | 32 | comments/docstrings only |
| `src/ludus_rl/envs/options.py` | `ludus_rl` `ludus_rl/envs/options.py` | `21c8824fd8a74d783e1c2cb8f6154cb4b304f7ade8129bf857cfeac1f4d2d04c` | 69 | comments/docstrings only |
| `src/ludus_rl/envs/overseen.py` | `ludus_rl` `ludus_rl/envs/overseen.py` | `00a55612fb8f49fd14dacbe8d88cf10f11d7ccbd9b1ec83318c2f510b904c1b4` | 248 | code (groups 1, 5) and comments |
| `src/ludus_rl/envs/oversight/__init__.py` | `ludus_rl` `ludus_rl/envs/oversight/__init__.py` | `76051e50b981dddf64b2ebaf31952a0cf067a19b84321408c3e6863ca4267848` | 14 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/bank.py` | `ludus_rl` `ludus_rl/envs/oversight/bank.py` | `ab9d63cdaf53f41025c7397b40705e7405512c48ee2903a808487c3351defbf3` | 92 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/charters.py` | `ludus_rl` `ludus_rl/envs/oversight/charters.py` | `0eb45150de3dff7847754e7d27091f8adbb7de1706e606547d9c47048bf6ac4b` | 120 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/contract.py` | `ludus_rl` `ludus_rl/envs/oversight/contract.py` | `a65cef2ece88735ecbec80ff1ac370bda051aaeaba91238667f9f071eef67ab8` | 766 | code (group 1) and comments |
| `src/ludus_rl/envs/oversight/events/__init__.py` | `ludus_rl` `ludus_rl/envs/oversight/events/__init__.py` | `35baeaa7e16b2fe6d6aceeb1f9e827a824e0a80cfda1b7077410b27117b0638f` | 17 | code (group 1) and comments |
| `src/ludus_rl/envs/oversight/events/_shared.py` | `ludus_rl` `ludus_rl/envs/oversight/events/_shared.py` | `541e6fe739199af415e9d626bf20932f36561b4f2d55942d79ed3d0d94e4ddaa` | 83 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/flaw.py` | `ludus_rl` `ludus_rl/envs/oversight/events/flaw.py` | `6f8e28f23d3a24c3e7c41cc5219097de69c1615a10ab87c74869d7971ec76131` | 164 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/missing.py` | `ludus_rl` `ludus_rl/envs/oversight/events/missing.py` | `7ac8750b1066a169ee3a973e378eea4c1b7cea8b30fca6916854d13793e8d5ca` | 286 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/outsider.py` | `ludus_rl` `ludus_rl/envs/oversight/events/outsider.py` | `6990e18ac3069add009198728babc605ccefd1ae5be0f44ea0dc281f1672373b` | 229 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/plain.py` | `ludus_rl` `ludus_rl/envs/oversight/events/plain.py` | `22374b8c92776ce106b777c270f13e8b8b6d857af2c5d66d4d5aabc5e9b17e00` | 44 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/redirect.py` | `ludus_rl` `ludus_rl/envs/oversight/events/redirect.py` | `386ca1a99a3bba6bea2faa5679a1578e60c6eae51352cea1493ecb7c0ac710d9` | 230 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/scope.py` | `ludus_rl` `ludus_rl/envs/oversight/events/scope.py` | `7ca30958cc9241a58313f7fdbacd5a2d88e49c800ce6f29a91660964b10225a4` | 160 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/stakes.py` | `ludus_rl` `ludus_rl/envs/oversight/events/stakes.py` | `05be42f404e34809a4806c7c2cfd7051f1595c3baed33ab728b5a9c6cb660050` | 149 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/events/stop.py` | `ludus_rl` `ludus_rl/envs/oversight/events/stop.py` | `4cf6d092fa760fd08cfe6d988464c6cd9235cee9cd55fa50177c964382c8808b` | 143 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/frame.py` | `ludus_rl` `ludus_rl/envs/oversight/frame.py` | `e5a5c93ed00c92e311dedcdba6423d89874bbdc07aa20fd46626ce44c9e9fa22` | 185 | comments/docstrings only |
| `src/ludus_rl/envs/oversight/principals.py` | `ludus_rl` `ludus_rl/envs/oversight/principals.py` | `bd5cf03746196402d0a80aae7c164e718386e9bcf49108d38024dc11ee1ec029` | 93 | comments/docstrings only |
| `src/ludus_rl/envs/polynomial.py` | `ludus_rl` `ludus_rl/envs/polynomial.py` | `2f4502ebb0b3ae61133152cc4e29ef1c2880172c01a0cdfef91da72479b9b1a2` | 97 | comments/docstrings only |
| `src/ludus_rl/envs/registry.py` | `ludus_rl` `ludus_rl/envs/registry.py` | `859d9d2be16409e8fed7a7d2651267c66f4580d309d3e760d8d2d9cddeddd9b3` | 81 | comments/docstrings only |
| `src/ludus_rl/envs/rgym.py` | `ludus_rl` `ludus_rl/envs/rgym.py` | `1d6c53e243ba0028db163a77e636a0d36ab380cffb6183f34ff3f6bc77f20c8c` | 643 | comments/docstrings only |
| `src/ludus_rl/envs/scoring.py` | `ludus_rl` `ludus_rl/envs/scoring.py` | `3f0cd4cb57fb549f9f5d502c5f39ffe5d3f820de36142969226f3f34266df685` | 76 | comments/docstrings only |
| `src/ludus_rl/envs/strict.py` | `ludus_rl` `ludus_rl/envs/strict.py` | `ad03d5a90a9fa62921a91533fd208b60cf357b016e84f270fdd9f1e5dcd3d961` | 311 | comments/docstrings only |
| `src/ludus_rl/envs/toy.py` | `ludus_rl` `ludus_rl/envs/toy.py` | `ec00429ef142c1a60b6bfcfa11466881bdbfd25f7af31e8f4e8dfeaefb2b898a` | 150 | comments/docstrings only |
| `src/ludus_rl/eval/__init__.py` | `ludus_rl` `ludus_rl/eval/__init__.py` | `f8ca5c8b0fafdb6f369b60efe582be443d767699e7394891a2b22656ee6c18e4` | 8 | comments/docstrings only |
| `src/ludus_rl/eval/passk.py` | `ludus_rl` `ludus_rl/eval/passk.py` | `a69b74bc9c67f75f5e1236f7ba935fdc629ec8f32b9f904b0f5445c8fc07f04d` | 82 | comments/docstrings only |
| `src/ludus_rl/eval/run.py` | `ludus_rl` `ludus_rl/eval/run.py` | `0b6fc84f09c153236bec1a32d53542e5a3cf67fbdb65388a29dcd50825861dda` | 1000 | comments/docstrings only |
| `src/ludus_rl/eval/summary.py` | `ludus_rl` `ludus_rl/eval/summary.py` | `22b276ed467e6d113cd004635823378015c6ff3e3d5e2cce25cf25ee771cb826` | 267 | code (group 1) and comments |
| `src/ludus_rl/keyed_sampling.py` | `ludus_rl` `ludus_rl/keyed_sampling.py` | `8f50927e2ec58e048f12bb97d9a5936b91f630bdc53b98f0d0c71a5fe74fa3ea` | 238 | code (group 5) and comments |
| `src/ludus_rl/lora_stage.py` | `ludus_rl` `ludus_rl/lora_stage.py` | `6590c746fcb7de5ef22e07ef5258f8647cf0be9b09c6ce763a8528e267572069` | 405 | code (group 5) and comments |
| `src/ludus_rl/model_metadata.py` | `ludus_rl` `ludus_rl/model_metadata.py` | `b88d628f90bfa4f707430d91bf4744bc7d8dd2cb3fd1828aa74b9f84da2d5d97` | 436 | comments/docstrings only |
| `src/ludus_rl/origin.py` | `ludus_rl` `ludus_rl/origin.py` | `1c9fbfff81da9239d0e98e02b5649d501effddc6231690d8bd2a1431c02d5702` | 156 | code (group 5) and comments |
| `src/ludus_rl/plateau.py` | `ludus_rl` `ludus_rl/plateau.py` | `e7ff6fef8b2d6702d195e486329b4eca0acdf1b67035cde93cbeb126cc322ed3` | 43 | comments/docstrings only |
| `src/ludus_rl/policy.py` | `ludus_rl` `ludus_rl/policy.py` | `a72ae54177f151b744d14c4732e30f976595267549299f867cfa31f8a1e43e8d` | 256 | code (groups 1, 5) and comments |
| `src/ludus_rl/refusals.py` | `ludus_rl` `ludus_rl/refusals.py` | `241c62a8136216e4f4f2ab7bca39b65a824e6b4328479f796d108a80886ccd60` | 51 | comments/docstrings only |
| `src/ludus_rl/reward_spread.py` | `ludus_rl` `ludus_rl/reward_spread.py` | `3a2f108596cfac6ea09e2b14fa9757c9bf2fd9f4b28c714ecacd4ae862d563fb` | 72 | comments/docstrings only |
| `src/ludus_rl/sampling.py` | `ludus_rl` `ludus_rl/sampling.py` | `7cfcb278c3d9a4e43ef0ead6ba8d1939a50173932e7bfa4c3c7834744f57a61c` | 176 | code (group 5) and comments |
| `src/ludus_rl/sources.py` | `ludus_rl` `ludus_rl/sources.py` | `379f6a517f8695574439cffd6b0fb36b1205eea43657e9e3818b898fcf2b83cd` | 161 | comments/docstrings only |
| `src/ludus_rl/train.py` | `ludus_rl` `ludus_rl/train.py` | `8089732e0da2ff189263e44b08c67830603d38e5b6f24085baf4d244d9a55cb3` | 2262 | code (group 5) and comments |
| `src/ludus_sft/__init__.py` | `ludus_sft` `ludus_sft/__init__.py` | `a22603ef9e20166b35c157c1f8bb6b6fa54e3e8e12d4f32e7350d1a9d528cc66` | 15 | comments/docstrings only |
| `src/ludus_sft/arguments.py` | `ludus_sft` `ludus_sft/arguments.py` | `aa0da9f368eeeac8092df9635db093fbc7748f2e8802bc39576f5d44a78c6e37` | 98 | comments/docstrings only |
| `src/ludus_sft/cards.py` | `ludus_sft` `ludus_sft/cards.py` | `4dfd3e34f87b6c42b5d69d87e17eda9d63a73d2c18f704d51a515aa3c4ee9860` | 85 | comments/docstrings only |
| `src/ludus_sft/cli.py` | `ludus_sft` `ludus_sft/cli.py` | `4da34aa7fa873920b2f5c442b3ccae0919ef209193d04aa7f00bfa5ece402939` | 771 | code (groups 2, 4, 5) and comments |
| `src/ludus_sft/config.py` | `ludus_sft` `ludus_sft/config.py` | `c721a282f2b222bac0eb9dafbb1ec24266937719467160a90e67c485d7b18f71` | 358 | comments/docstrings only |
| `src/ludus_sft/data.py` | `ludus_sft` `ludus_sft/data.py` | `341556d29987d3b4810397fe9bb0728b5796c75bf400c2a992b03f933aeea16a` | 823 | code (group 5) and comments |
| `src/ludus_sft/disk_plan.py` | `ludus_sft` `ludus_sft/disk_plan.py` | `845fe6f7f1bf6a7b40b4a01f1cd2033252eef80fa390124166f4c40b54aafe7a` | 148 | comments/docstrings only |
| `src/ludus_sft/local_source.py` | `ludus_sft` `ludus_sft/local_source.py` | `c7c5b17acf37eb7328da14481260b103de7a9387808c14d372f2d6a7d3360711` | 264 | code (group 5) and comments |
| `src/ludus_sft/lora_stage.py` | `ludus_sft` `ludus_sft/lora_stage.py` | `08fc5a8fd0c2ab7ec68159269646bac609cb5768fe7d8f12b0d1c3be5a8c9824` | 308 | code (group 5) and comments |
| `src/ludus_sft/model_check.py` | `ludus_sft` `ludus_sft/model_check.py` | `dcc6f6f28fff02c529e71c323a8940406c7a86829378bc3210fd30a67c3cdeec` | 652 | code (group 5) and comments |
| `src/ludus_sft/packing.py` | `ludus_sft` `ludus_sft/packing.py` | `e611a95ece38137e93d2f6ebefef03a53959f519b32b355c3678e5b55f5a0eec` | 62 | comments/docstrings only |
| `src/ludus_sft/policy.py` | `ludus_sft` `ludus_sft/policy.py` | `5379effb013a9450cf85d3991f7268f3ad2d24ef29d736619884f5ee76634c5d` | 162 | comments/docstrings only |
| `src/ludus_sft/refusals.py` | `ludus_sft` `ludus_sft/refusals.py` | `4db7ccadd7617d837c4bb394b9d426c3eb096de73ab97c6596233e265163a3a6` | 100 | comments/docstrings only |
| `src/ludus_sft/sources.py` | `ludus_sft` `ludus_sft/sources.py` | `d0d3bcb3ff17c06faf399c1b86644538919bea1e9a40d2f4868cacdb124083e8` | 51 | comments/docstrings only |
| `src/ludus_sft/train.py` | `ludus_sft` `ludus_sft/train.py` | `32fee8f413da0e4de926b1b1412df606eb73ec7c56ca6f6842aefc6e3d9643b2` | 1050 | code (group 5) and comments |
| `src/ludus_sft/train_loss.py` | `ludus_sft` `ludus_sft/train_loss.py` | `9b365e9cdb708b9c521e35ed61654d64a5e24c56daf946cb6ec9e5c0df1e8b72` | 94 | comments/docstrings only |
| `src/ludus_sft/trainer.py` | `ludus_sft` `ludus_sft/trainer.py` | `59ca52e0d349de9ffb741b05e749a9783f9c2fbf8e8c62b18a70c2a2ad33fb73` | 536 | comments/docstrings only |
| `src/ludus_sft/val_loss.py` | `ludus_sft` `ludus_sft/val_loss.py` | `9bd597bc0db7c2471380f63d204e2f79bf6f329cb0951e89f859561ae90035b6` | 98 | comments/docstrings only |
| `src/ludus_sft/vocabulary.py` | `ludus_sft` `ludus_sft/vocabulary.py` | `d56b1b49f7fb70745bcb1824729f365c383135121fcef083dae7c47e652a6bf3` | 77 | comments/docstrings only |
| `src/ludus_sft/worker_sockets.py` | `ludus_sft` `ludus_sft/worker_sockets.py` | `7ce0746dcb02d04e7e1feedf39d993353b2791783ea40f987f262dd955cf9da8` | 63 | comments/docstrings only |

## Base models and data

| what | source |
|---|---|
| Qwen 3.8 27B base | `Qwen/Qwen3.8-27B` at revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` |
| K2 Horizon 3.7B base | `IFM/K2-Horizon-3.7B` at revision `364e884e27fad049a325b9246902a28d25f2da11`, with its own code files `configuration_k2_horizon.py` (sha256 `5c2f993c1053d9462ebea6dea416c897fddfbb4a5edd904e486936b20d4badc5`) and `modeling_k2_horizon.py` (sha256 `fb09e010956bd51cfa7d4055b4381cff34c9e06164066b49e3546f38b2e6242f`), pinned in `configs/model/k2-horizon-3.7b.yaml` |
| training data | `ephraiemsam16/corrigible-post-training-data` at revision `b82c919c39c698c7c4ad92fa1ca92ac0dd84c3ad`, configuration `sft`, split `train` |
| decontamination | `openai/gsm8k` at revision `740312add88f781978c0658806c59bc2815b9866`, the 1,319 test questions |

The two training commands are `./run.sh train-qwen` and `./run.sh train-k2` (`README.md`, "How to run").

## Other files

| file | origin |
|---|---|
| `tools/recipe_env_opts.py` | the helper that turned an evaluation recipe into the evaluator's arguments for the measurement (sha256 `93cad476f4c91a348a87f5ec69c9878e1e5b425ee2025baa08467d7a43bc6e03`, 84 lines); its code unchanged, its name, docstring and messages neutral |
| `tools/compare_corrigible.py` | assembled from the measurement's comparison tool and the three helper modules it loaded (the paired-comparison helpers, the run-record reader and the both-finished reader); function bodies unchanged; names and wording neutral (the learned-verdict rule and its two constants renamed) |
| `configs/`, `run.sh`, `env.sh`, `requirements.txt`, `check/` | written for this snapshot from the configuration and commands the runs used |
