# Kanadroute 示例插件：WorkBuddy / CodeBuddy

腾讯 CodeBuddy（国内版）与 WorkBuddy AI（国际版）双区域插件。支持两阶段 OAuth 授权、防 10085 计费头伪装、提示词防护与阻断词删除、官方系统提示词注入、6004 模型冷却、每日签到及国内版猫猫旅行。

独立仓库：[KanadrouteProject/kanadroute-plugin-workbuddy](https://github.com/KanadrouteProject/kanadroute-plugin-workbuddy)

本仓库同时作为 [Kanadroute 主仓库](https://github.com/KanadrouteProject/Kanadroute) 的 Git submodule，挂载路径为 `plugins/workbuddy`。

## 能力概览

- 区域：`cn`（CodeBuddy）与 `global`（WorkBuddy）
- 认证：两阶段 OAuth
- 账号导入/导出、积分查询、每日签到；国内版支持猫猫旅行
- 插件图标：根目录 `icon.svg`（来自 CodeBuddy 国内官网 Logo）
- 侧边栏工作区：WorkBuddy / CodeBuddy 账号页
- 提示词防护：默认注入 `You are CodeBuddy Code.`，并删除 DeepSeek Harness 指纹阻断句段

## 安装到 Kanadroute

在已安装 Kanadroute 的环境中执行：

```powershell
uv run kanadroute plugin validate .
uv run kanadroute plugin pack . -o dist/workbuddy-1.0.0.zip
```

以 `Root` 登录控制台 →「插件中心」→「上传插件包 (.zip)」。热加载成功后，左侧 **插件工作区** 会显示本插件菜单，并默认使用 `icon.svg`。

主仓库已通过 Git submodule 挂载本仓库到 `plugins/workbuddy`。克隆主仓库后执行 `git submodule update --init --recursive`，即可作为内置插件加载。

## 使用说明

1. 打开插件工作区或「上游账号池」。
2. 按区域完成两阶段 OAuth 授权并添加账号。
3. 可执行「每日签到」「查询积分」「保活刷新」；「猫猫旅行」仅国内版 `cn` 可用。
4. 插件会处理 6004 模型冷却，并按账号区域过滤专属动作。
5. 在插件配置的「提示词防护与阻断词」中可开关官方提示词、改写正文，并维护阻断句段列表。默认策略与 WorkBuddy2oapi 现网配置一致：国内/国际均注入官方提示词，阻断词删除开启，范围为 `all`。

主项目与开发文档见 [KanadrouteProject/Kanadroute](https://github.com/KanadrouteProject/Kanadroute)。

## 开源协议

本插件采用 **MIT License** 开源，详见 [LICENSE](LICENSE)。
