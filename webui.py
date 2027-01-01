# -*- coding: utf-8 -*-
"""听写台 · 本地网页界面
双击 1_启动语音转文字.bat 后在浏览器里操作：拖文件 → 选引擎 → 出文字和字幕
"""
import os
import re
import sys
import time
import atexit
import threading
import traceback

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# 彻底关掉 Gradio 使用统计：必须在 import gradio 之前设置，它只在导入时读一次
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

import gradio as gr
import asr_engine as A
import proofread as P
import diarize as DR
import edit_audio as E

_PROOF = None


def get_proofreader(log=print):
    """全局单例：只在第一次用到时启动本地校对模型"""
    global _PROOF
    if _PROOF is None:
        _PROOF = P.Proofreader(log=log)
    return _PROOF


def _shutdown():
    """退出时把校对服务一起收掉。不然 llama-server 会留在后台常驻，一直占着显存"""
    pr = _PROOF
    if pr is not None:
        try:
            pr.close()
        except Exception:
            pass


atexit.register(_shutdown)

FILE_TYPES = [
    "video", "audio",
    ".mp4", ".mkv", ".mov", ".avi", ".flv", ".webm", ".m4v", ".ts", ".wmv", ".mpg", ".mpeg",
    ".mp3", ".wav", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".wma", ".amr", ".aiff",
]

CSS = """
/* ---------- 专业工具版：应用栏 + 左侧设置栏 + 右侧工作区 ---------- */
gradio-app, body {
  background: #f4f5f7 !important;
}
gradio-app, .gradio-container {
  min-height: 0 !important;
  height: auto !important;
}
gradio-app { display: block !important; }
.gradio-container { align-self: flex-start !important; }
.gradio-container {
  max-width: 1332px !important;
  margin: 22px auto 30px !important;
  padding: 0 30px 28px !important;
  background: #ffffff !important;
  border: 1px solid #e4e7ec !important;
  border-radius: 14px !important;
  box-shadow: 0 2px 10px rgba(16, 24, 40, .05) !important;
  font-family: -apple-system, "PingFang SC", "Microsoft YaHei", "Segoe UI", Roboto, sans-serif !important;
  font-size: 13px !important;
  color: #1f2329 !important;
}
/* HTML 组件统一去掉内边距，让应用栏与内容区同一条左基准线 */
.gradio-container .html-container {
  padding: 0 !important;
  margin: 0 !important;
}
/* 应用栏 */
.appbar {
  display: flex; align-items: center; justify-content: space-between;
  padding: 0 0 14px;
  border-bottom: 1px solid #e4e7ec;
  margin-bottom: 18px;
}
.brand { display: flex; align-items: center; gap: 11px; }
.logo {
  width: 30px; height: 30px; border-radius: 8px;
  background: #0f9f74; display: flex; align-items: center; justify-content: center;
  flex: 0 0 auto;
}
.logo svg { width: 17px; height: 17px; }
.app-name { font-size: 14px; font-weight: 600; letter-spacing: .01em; }
.app-sub { font-size: 12px; color: #8a919c; margin-top: 2px; }
.badge {
  font-size: 12px; font-weight: 500; color: #0d7f5d;
  background: #e9f7f1; border: 1px solid #cfeade;
  padding: 3px 9px; border-radius: 999px; white-space: nowrap;
}
/* 功能区：每块独立成卡，靠边界而不是留白来分区 */
.gradio-container .panel {
  background: #ffffff !important;
  border: 1px solid #e2e6ec !important;
  border-radius: 11px !important;
  padding: 14px 16px 16px !important;
  gap: 10px !important;
  box-shadow: none !important;
}
/* 卡片不因栏高被拉伸，高度只由内容决定 */
.gradio-container .side > .blockpanel { flex: 0 0 auto !important; }
.gradio-container .workspace > .column:last-child > .blockpanel { flex: 0 0 auto !important; }
.gradio-container .workspace > .column:last-child > .blockpanel:last-child { flex: 1 1 auto !important; }
/* 两栏卡片间距一致，第二排卡片顶边才能对齐 */
.gradio-container .workspace > .column:last-child { gap: 12px !important; }
/* 分组标题：与产品名同字号，说明文字另起一档 */
.sec {
  font-size: 14px; font-weight: 600; color: #1f2329;
  letter-spacing: .01em;
  margin: 0;
}
.sec.first { margin-top: 0; }
/* 控件外壳：白底、细边、无阴影；所有控件统一 1px 边 + 9px 圆角 */
.gradio-container .block, .gradio-container .form {
  border-radius: 9px !important;
  border-color: #e4e7ec !important;
  background: #ffffff !important;
  box-shadow: none !important;
}
.gradio-container .block:focus-within {
  border-color: #0f9f74 !important;
  box-shadow: 0 0 0 3px rgba(15, 159, 116, .08) !important;
}
/* 文字层级统一：标题 11.5 / 控件与正文 13 / 按钮页签 12.5 / 说明与日志 12 */
.gradio-container label,
.gradio-container fieldset > span,
.gradio-container label > span,
.gradio-container span.svelte-jdcl7l {
  background: transparent !important;
  color: #4b5563 !important;
  font-weight: 500 !important;
  font-size: 13px !important;
}
.gradio-container textarea,
.gradio-container input[type="text"] {
  font-size: 13px !important;
}
/* 单选项：不再给整组套一个像输入框的外框，做成干净的行式选项 */
.gradio-container fieldset.optlist.block {
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  background: transparent !important;
  padding: 0 !important;
  gap: 0 !important;
  height: auto !important;
  min-height: 0 !important;
}
/* 勾选项：和单选同一套行式排法，同样不套外框 */
.gradio-container .form .checkrow.block {
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  padding: 0 !important;
  min-height: 0 !important;
  height: auto !important;
  background: transparent !important;
}
.gradio-container .form .checkrow.block label {
  display: flex !important;
  align-items: center !important;
  width: 100% !important;
  box-sizing: border-box !important;
  height: 34px !important;
  min-height: 34px !important;
  padding: 0 8px !important;
  margin: 0 !important;
  border: none !important;
  border-radius: 6px !important;
  box-shadow: none !important;
  cursor: pointer !important;
}
.gradio-container .form .checkrow.block label:hover { background: #f4faf7 !important; }
/* 圆点与勾：统一尺寸、统一绿色、和文字的间距一致 */
.gradio-container fieldset.optlist.block input[type="radio"],
.gradio-container .form .checkrow.block input[type="checkbox"] {
  width: 15px !important;
  height: 15px !important;
  margin: 0 9px 0 0 !important;
  accent-color: #0f9f74 !important;
  flex: 0 0 auto !important;
}
.gradio-container form:has(.optlist) {
  height: auto !important;
  min-height: 0 !important;
  padding-bottom: 0 !important;
}
/* 下拉框：标签移到框外，做成和分组标题同级的说明文字 */
.gradio-container .langsel {
  border: none !important;
  background: transparent !important;
  padding: 0 0 3px 0 !important;   /* 留 3px：框是 1px 外扩阴影，不留就会被 overflow 裁掉底边 */
  margin-top: 12px !important;
  overflow: visible !important;
}
.gradio-container .langsel .container > .wrap,
.gradio-container .langsel .wrap:not(.default) {
  border: 1px solid #dde1e7 !important;   /* 用真边框画，1px 外扩阴影会被浮点取整吃掉半像素 */
  box-shadow: none !important;
  border-radius: 9px !important;
  box-sizing: border-box !important;
  height: 38px !important;
  min-height: 38px !important;
}
.gradio-container .langsel .container { padding: 0 !important; }
.gradio-container .langsel span[data-testid="block-info"] {
  font-size: 12px !important;
  font-weight: 600 !important;
  color: #6b7280 !important;
  letter-spacing: .06em;
  margin-top: 4px !important;
  margin-bottom: 6px !important;
}
/* 主按钮 */
.gradio-container button.primary {
  border: none !important;
  background: #0f9f74 !important;
  color: #fff !important;
  font-weight: 600 !important;
  font-size: 14px !important;
  height: 42px !important;
  border-radius: 9px !important;
  box-shadow: 0 1px 2px rgba(15, 159, 116, .3) !important;
}
.gradio-container button.primary:hover { background: #0c8a65 !important; }
/* 次要按钮 */
.gradio-container button.secondary,
.gradio-container button.sm {
  border: 1px solid #e4e7ec !important;
  background: #fff !important;
  color: #374151 !important;
  font-size: 13px !important;
  font-weight: 500 !important;
  border-radius: 7px !important;
  box-shadow: none !important;
  height: 30px !important;
}
.gradio-container button.secondary:hover { border-color: #c9cfd8 !important; background: #fafbfc !important; }
/* 运行日志：虚线框在外层，文字滚到边缘时淡出，始终留着边距感 */
.gradio-container .logbox,
.gradio-container .logbox.block,
.gradio-container .scrollbox,
.gradio-container .tabs .tabitem .scrollbox.block {
  border: 1px dashed #d3d9e1 !important;
  background: #fcfdfe !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  padding: 0 !important;
  overflow: hidden !important;
  transition: border-color .15s ease !important;
}
/* 鼠标移上去变绿虚线，跟"点击上传"那块保持一致。
   form 里的这几块自带内联 border-style，改 border-color / border 简写都会被它吃掉，
   改用 outline 叠一条同位置的绿虚线（offset -1px 正好压在原边框上）。 */
.gradio-container .logbox:hover,
.gradio-container .logbox.block:hover,
.gradio-container .scrollbox:hover,
.gradio-container .tabs .tabitem .scrollbox.block:hover,
.gradio-container .fileout:hover {
  border-color: #0f9f74 !important;
  outline: 1px dashed #0f9f74 !important;
  outline-offset: -1px !important;
}
.gradio-container .logbox .container,
.gradio-container .scrollbox .container,
.gradio-container .logbox .input-container,
.gradio-container .scrollbox .input-container {
  border: none !important;
  padding: 0 !important;
  margin: 0 !important;
}
.logbox textarea,
.scrollbox textarea {
  border: none !important;
  background: transparent !important;
  color: #0f9f74 !important;
  -webkit-mask-image: linear-gradient(to bottom, transparent 0, #000 20px, #000 100%);
  mask-image: linear-gradient(to bottom, transparent 0, #000 20px, #000 100%);
}
.logbox textarea {
  font-size: 13px !important;
  line-height: 1.78 !important;
  height: 236px !important;   /* 236 + 上下各 1px 边框 = 238，跟原来一样高 */
  max-height: 236px !important;
  padding: 22px 14px 12px !important;
}
/* 生成文件页签：与其它页签同高、同款虚线框 */
.gradio-container .fileout {
  height: 450px !important;
  border: 1px dashed #d3d9e1 !important;
  background: #fcfdfe !important;
  border-radius: 10px !important;
  box-shadow: none !important;
  overflow: hidden !important;
  margin: 0 !important;
  padding: 12px 14px !important;
}
.gradio-container .fileout .label-wrap,
.gradio-container .fileout label {
  font-size: 12px !important;
  color: #8a919c !important;
  margin-bottom: 6px !important;
}
/* 结果正文：同一套虚线外框 + 淡出遮罩，可编辑 */
/* 其余页签仍带一行复制按钮，正文框相应少 42px，四个页签总高一致 */
.gradio-container .tabs > .tabitem:has(.toolbar) .scrollbox textarea {
  height: 380px !important;
  min-height: 380px !important;
}
.scrollbox textarea {
  font-size: 13px !important;
  line-height: 1.9 !important;
  height: 448px !important;
  min-height: 448px !important;
  max-height: none !important;
  overflow-y: auto !important;
  resize: vertical !important;
  padding: 22px 16px 14px !important;
}
/* 细滚动条 */
.gradio-container textarea::-webkit-scrollbar { width: 8px !important; height: 8px !important; }
.gradio-container textarea::-webkit-scrollbar-thumb {
  background: #d3d9e0 !important; border-radius: 4px !important;
}
.gradio-container textarea::-webkit-scrollbar-thumb:hover { background: #bfc7d0 !important; }
.gradio-container textarea::-webkit-scrollbar-track { background: transparent !important; }
/* 页签：不画贯穿横线，只用绿色短条标当前项，和区块标题保持一致 */
.gradio-container .tab-nav, .gradio-container .tabs > .tab-nav {
  border-bottom: none !important;
  gap: 0 !important;
  padding: 0 !important;
  margin-bottom: 0 !important;
  background: transparent !important;
}
.gradio-container .tab-nav button,
.gradio-container button[role="tab"] {
  font-size: 13px !important;
  font-weight: 500 !important;
  color: #8a919c !important;
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  border-radius: 0 !important;
  padding: 2px 2px 8px !important;
  margin: 0 22px 0 0 !important;
  box-shadow: none !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  color: #1f2329 !important;
  border-bottom-color: #0f9f74 !important;
  font-weight: 600 !important;
}
.gradio-container .tabitem { padding-top: 0 !important; border: none !important; }
.gradio-container .tabitem .toolbar { margin-top: 12px !important; }
/* 右侧区块之间不额外拉开，与左侧标题到控件的间距保持一致 */
.gradio-container .logbox { margin-top: 0 !important; }
/* 页脚提示 */
.hint {
  font-size: 12px; line-height: 1.75; color: #8a919c;
  margin-top: 12px; padding-top: 11px; border-top: 1px solid #eceef1;
}
/* 分组标题与提示不是卡片，只是一行文字 */
.gradio-container .sechead,
.gradio-container .hintbox {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 0 !important;
  min-height: 0 !important;
}
.gradio-container .sechead .prose,
.gradio-container .hintbox .prose { margin: 0 !important; }
.gradio-container .sechead .html-container,
.gradio-container .hintbox .html-container {
  padding: 0 !important; margin: 0 !important; min-height: 0 !important;
}
.gradio-container .sechead { height: auto !important; }
.gradio-container .sechead .sec { margin: 0 0 10px 0 !important; }
.gradio-container .hintbox .hint { border-top: none; margin: 0 !important; padding: 0 !important; }
/* 左栏底部说明沉底，与右栏底边齐 */
.gradio-container .foothint { margin-top: auto !important; }
/* 单选：竖向整行排列，行高与勾选行一致，行间不画分隔线 */
.gradio-container fieldset { gap: 0 !important; }
.gradio-container fieldset label {
  display: flex !important;
  align-items: center !important;
  width: 100% !important;
  box-sizing: border-box !important;
  height: 34px !important;
  min-height: 34px !important;
  padding: 0 8px !important;
  margin: 0 !important;
  border-radius: 6px !important;
  box-shadow: none !important;
  border: none !important;
  cursor: pointer !important;
}
.gradio-container fieldset label:hover { background: #f4faf7 !important; }
/* 工具条：按钮按内容宽度，不铺满 */
.gradio-container .toolbar {
  gap: 8px !important;
  align-items: center !important;
  margin-bottom: 12px !important;
}
/* 文字稿页签行最右：绿色线性图标的复制 / 保存 */
.gradio-container .tabs { position: relative !important; }
/* 页签面板默认自带定位，会把图标按钮拽到页签行下方，这里解除 */
.gradio-container .tabs .tabitem { position: static !important; }
.gradio-container .column:has(> .tbaractions) { position: static !important; }
/* 正文框吃掉页签下方剩余高度，底部不留白 */
.gradio-container .tabs { display: flex !important; flex-direction: column !important; }
.gradio-container .tabs > .tabitem {
  display: flex !important;
  flex-direction: column !important;
  flex: 1 1 auto !important;
  min-height: 0 !important;
}
/* 非激活页签由 Gradio 用内联 display:none 隐藏，别被上面的 flex 顶回来 */
.gradio-container .tabs > .tabitem[style*="display:none"],
.gradio-container .tabs > .tabitem[style*="display: none"] {
  display: none !important;
}
.gradio-container .tabs > .tabitem > .block.scrollbox {
  flex: 1 1 auto !important;
  min-height: 0 !important;
}
.gradio-container .tbaractions {
  position: absolute !important;
  top: -2px !important;
  right: 0 !important;
  left: auto !important;
  width: auto !important;
  margin: 0 !important;
  padding: 0 !important;
  gap: 8px !important;
  flex-wrap: nowrap !important;
  z-index: 30 !important;
}
.gradio-container .tbaractions .iconbtn {
  position: relative !important;
  width: 28px !important;
  min-width: 28px !important;
  max-width: 28px !important;
  height: 28px !important;
  min-height: 28px !important;
  padding: 0 !important;
  flex: 0 0 auto !important;
  font-size: 0 !important;
  color: transparent !important;
  line-height: 0 !important;
  border: 1px solid #e4e7ec !important;
  border-radius: 7px !important;
  background-color: #ffffff !important;
  background-repeat: no-repeat !important;
  background-position: center !important;
  background-size: 16px 16px !important;
  box-shadow: none !important;
}
.gradio-container .tbaractions .iconbtn:hover {
  border-color: #0f9f74 !important;
  background-color: #f2fbf7 !important;
}
.gradio-container .tbaractions .iconbtn-copy {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230f9f74' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Crect x='9' y='9' width='12' height='12' rx='2.5'/%3E%3Cpath d='M5 15V5.5A2.5 2.5 0 0 1 7.5 3H17'/%3E%3C/svg%3E") !important;
}
.gradio-container .tbaractions .iconbtn-save {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230f9f74' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 4v10'/%3E%3Cpath d='M8 10.5l4 4 4-4'/%3E%3Cpath d='M5 19.5h14'/%3E%3C/svg%3E") !important;
}
.gradio-container .tbaractions .iconbtn-trans {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%230f9f74' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3.5 5.5h8'/%3E%3Cpath d='M7.5 5.5v1.2c0 3.1-1.9 5.6-4.6 6.8'/%3E%3Cpath d='M4.3 9.2c1 1.9 2.9 3.3 5.1 3.9'/%3E%3Cpath d='M12.7 19l3.2-8.4h.6l3.2 8.4'/%3E%3Cpath d='M13.9 16.2h4.4'/%3E%3C/svg%3E") !important;
}
.gradio-container .tbaractions .iconbtn::after {
  content: "";
  position: absolute;
  top: calc(100% + 6px);
  right: 0;
  padding: 4px 8px;
  font-size: 11px;
  line-height: 16px;
  color: #ffffff;
  background: #2a2f36;
  border-radius: 5px;
  white-space: nowrap;
  opacity: 0;
  pointer-events: none;
  transition: opacity .12s ease;
  z-index: 40;
}
.gradio-container .tbaractions .iconbtn-copy::after { content: "复制正文"; }
.gradio-container .tbaractions .iconbtn-copy-srt::after { content: "复制字幕"; }
.gradio-container .tbaractions .iconbtn-copy-lrc::after { content: "复制歌词"; }
.gradio-container .tbaractions .iconbtn-copy-proof::after { content: "复制清单"; }
.gradio-container .tbaractions .iconbtn-save::after { content: "保存全部，下载 TXT"; }
.gradio-container .tbaractions .iconbtn-trans::after { content: "只翻译当前文本"; }
.gradio-container .tbaractions .iconbtn-dl-srt::after { content: "保存并下载 SRT"; }
.gradio-container .tbaractions .iconbtn-dl-lrc::after { content: "保存并下载 LRC"; }
.gradio-container .tbaractions .iconbtn:hover::after { opacity: 1; }
/* 剪辑页签：状态说明要能换行，不能像页签工具行那样挤成一行省略号 */
.gradio-container .clipinfo {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  margin: 10px 0 2px 0 !important;
  min-height: 20px !important;
}
.gradio-container .clipinfo .prose,
.gradio-container .clipinfo p {
  margin: 0 !important;
  padding: 0 !important;
  font-size: 12.5px !important;
  line-height: 1.65 !important;
  color: #0d7f5d !important;
  white-space: normal !important;
}
.gradio-container .clipplayer {
  margin-top: 2px !important;
}
/* 保存结果提示独占一行，与正文框留同样间隙 */
.gradio-container .savebar {
  margin: 12px 0 !important;
  min-height: 30px !important;
}
/* 保存结果提示挪到页签行右侧，图标左边 */
.gradio-container .tbaractions .saveinfo {
  height: 28px !important;
  min-height: 28px !important;
  max-width: 280px !important;
  margin: 0 2px 0 0 !important;
  justify-content: flex-end !important;
}
.gradio-container .tbaractions .saveinfo .prose,
.gradio-container .tbaractions .saveinfo p {
  padding-left: 0 !important;
  line-height: 28px !important;
}
/* 保存结果提示：无边框小字 */
.gradio-container .saveinfo {
  border: none !important;
  background: transparent !important;
  box-shadow: none !important;
  padding: 0 !important;
  min-height: 30px !important;
  height: 30px !important;
  display: flex !important;
  align-items: center !important;
  overflow: visible !important;
}
.gradio-container .saveinfo .prose, .gradio-container .saveinfo p {
  margin: 0 !important;
  padding-left: 10px !important;
  font-size: 12px !important;
  line-height: 30px !important;
  color: #0d7f5d !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
}
/* 文件拖拽区：白卡片里需要有边界；高度锁死，空态与有文件时一样高 */
.gradio-container .dropzone {
  border: 1px dashed #d3d9e1 !important;
  background: #fcfdfe !important;
  border-radius: 10px !important;
  height: 238px !important;
  min-height: 238px !important;
  max-height: 238px !important;
  overflow: hidden !important;
  display: flex !important;
  flex-direction: column !important;
  justify-content: center !important;
}
.gradio-container .dropzone:hover { border-color: #0f9f74 !important; }
/* 有文件时框不变形：仍是同一个虚线框，文件行落在框内居中 */
.gradio-container .dropzone:has(.file-preview) {
  padding: 12px !important;
}
.gradio-container .dropzone .file-preview-holder {
  width: 100% !important;
  height: 40px !important;
  padding: 0 !important;
  margin: 0 !important;
  overflow: hidden !important;
  background: #ffffff !important;
  border: 1px solid #e4e7ec !important;
  border-radius: 9px !important;
}
/* 文件行重排成单行 flex，不再依赖表格行高，避免音频预览撑出一块空白 */
.gradio-container .dropzone .file-preview {
  display: block !important;
  width: 100% !important;
  background: transparent !important;
  border: none !important;
}
.gradio-container .dropzone .file-preview tbody { display: block !important; }
.gradio-container .dropzone .file-preview,
.gradio-container .dropzone .file-preview tbody,
.gradio-container .dropzone .file-preview tr.file {
  margin: 0 !important;
  padding: 0 !important;
}
.gradio-container .dropzone .file-preview tr.file {
  display: flex !important;
  align-items: center !important;
  height: 40px !important;
}
.gradio-container .dropzone .file-preview tr:not(.file) { display: none !important; }
.gradio-container .dropzone .file-preview td {
  display: block !important;
  height: 40px !important;
  line-height: 40px !important;
  padding: 0 12px !important;
  border: none !important;
  font-size: 13px !important;
  color: #1f2329 !important;
  box-shadow: none !important;
  background: transparent !important;
}
.gradio-container .dropzone .file-preview td.filename {
  flex: 1 1 auto !important;
  min-width: 0 !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
  white-space: nowrap !important;
  font-weight: 500 !important;
  color: #1f2329 !important;
}
.gradio-container .dropzone .file-preview td.download {
  flex: 0 0 auto !important;
  font-size: 12px !important;
  color: #8a919c !important;
  text-align: right !important;
  white-space: nowrap !important;
  padding-right: 46px !important;
}
.gradio-container .dropzone .file-preview td.download * { color: #8a919c !important; }
.gradio-container .dropzone .file-preview td.download svg { width: 13px !important; height: 13px !important; }
/* 有文件时操作图标收进文件行右侧，去掉用不上的“重新上传” */
.gradio-container .dropzone:has(.file-preview) .icon-button-wrapper {
  top: 50% !important;
  right: 8px !important;
  transform: translateY(-50%) !important;
  gap: 2px !important;
}
.gradio-container .dropzone:has(.file-preview) .icon-button-wrapper button:first-child { display: none !important; }
.gradio-container .dropzone:has(.file-preview) .icon-button-wrapper .icon-button { width: 24px !important; height: 24px !important; }
/* 空态只留图标和一句“点击上传”，去掉拖放说明与 “- 或 -” */
.gradio-container .dropzone .upload-container .wrap { font-size: 0 !important; }
.gradio-container .dropzone .upload-container .or { display: none !important; }
.gradio-container .dropzone .upload-container .wrap::after {
  content: "点击上传";
  display: block;
  font-size: 13px;
  font-weight: 500;
  line-height: 1.4;
  color: #0f9f74;
  margin-top: 12px;
}
.gradio-container .upload-container, .gradio-container .file-preview {
  border-radius: 9px !important;
}
/* 两栏等高，左栏底部提示沉底，底边与右栏对齐 */
.gradio-container .workspace { align-items: stretch !important; gap: 20px !important; }
.gradio-container .side {
  display: flex !important;
  flex-direction: column !important;
  gap: 12px !important;
  padding-right: 0 !important;
}
/* 去掉 gradio 自带页脚 */
footer { display: none !important; }
"""

# 复制时剔掉程序自己加的分隔行 ===== 文件名 ===== ，只复制正文（含用户改动）
COPY_JS = r"""
(text) => {
  const clean = (text || '').split('\n')
    .filter(line => !/^={3,}.*={3,}$/.test(line.trim()))
    .join('\n').replace(/\n{3,}/g, '\n\n').trim();
  try {
    navigator.clipboard.writeText(clean);
  } catch (e) {
    const ta = document.createElement('textarea');
    ta.value = clean;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand('copy');
    document.body.removeChild(ta);
  }
}
"""


# 日志更新后自动滚到底，让最新一行始终可见
SCROLL_LOG_JS = r"""
() => {
  const ta = document.querySelector('.logbox textarea');
  if (ta) { ta.scrollTop = ta.scrollHeight; }
}
"""

# 保存完直接把文件交给浏览器下载，不用再去「生成文件」页签找
DOWNLOAD_JS = r"""
(path) => {
  window.__dlJs = (window.__dlJs || []).concat([path]);
  if (!path) return;
  const url = '/gradio_api/file=' + path.split('\\').join('/');
  const a = document.createElement('a');
  a.href = url;
  a.download = path.split('\\').pop();
  document.body.appendChild(a);
  a.click();
  a.remove();
}
"""


def _path_of(f):
    if f is None:
        return None
    if isinstance(f, str):
        return f
    for attr in ("path", "name"):
        v = getattr(f, attr, None)
        if v:
            return v
    return str(f)


def spin(logs, work, interval=0.36, tail=9):
    """在后台跑 work()，期间每 0.36s 给日志最后一行加跳动的小点，让人看到还在跑。
    yield 的是日志文本快照；跑完后把结果放进返回的字典。"""
    box = {}

    def target():
        try:
            box["v"] = work()
        except BaseException as exc:  # 交给外层按原有逻辑处理
            box["e"] = exc

    th = threading.Thread(target=target, daemon=True)
    th.start()
    dots = (" .", " ..", " ...")
    k = 0
    while True:
        base = (logs[-tail:] if logs else ["处理中"])
        last = base[-1][:-1] if base[-1].endswith("…") else base[-1]  # 行尾已有省略号就并成一个
        yield "\n".join(base[:-1] + [last + dots[k % 3]])
        if not th.is_alive():
            break
        time.sleep(interval)
        k += 1
    th.join()
    if "e" in box:
        raise box["e"]
    return box


def run(files, engine, lang, do_proof, do_trans, diar=False, spk_num="两人", progress=gr.Progress()):
    if not files:
        yield "⚠️ 请先拖入或选择视频 / 音频文件", "", "", "", "", []
        return
    # 勾了说话人分离却没装模型时，说清楚缺什么、去哪儿补，别让它跑到一半才报错
    if diar and not DR.available():
        miss = "、".join(os.path.relpath(p, A.ROOT) for p in DR.missing_files())
        yield (f"⚠️ 说话人分离模型不全，缺：{miss}\n"
               "按 README「安装 → 3. 说话人分离模型」下载这两个文件后重试；"
               "暂时不想装就把「区分说话人」的勾去掉，其它功能照常"), "", "", "", "", []
        return
    _LAST.clear()
    files = files if isinstance(files, list) else [files]
    paths = [p for p in (_path_of(f) for f in files) if p]

    kind_map = {
        "自动检测语种": "auto",
        "Paraformer · 中文": "zh",
        "Whisper large-v3 · 多语种": "whisper",
        # 兼容旧界面文案
        "自动（检测语种后选引擎）": "auto",
        "中文 Paraformer（中文最快最准）": "zh",
        "Whisper large-v3（多语种 / GPU）": "whisper",
    }
    kind = kind_map.get(engine, "auto")
    language = None if lang == "自动" else {"中文": "zh", "英文": "en", "日文": "ja", "韩文": "ko"}.get(lang)

    logs, all_text, all_srt, all_lrc, downloads, all_proof = [], [], [], [], [], []
    t_start = time.time()

    def live():
        """运行中的日志快照：只留最近几行，保证最新一条始终在可视区"""
        return "\n".join(logs[-9:])

    def hold():
        return (gr.update(),) * 5

    for idx, path in enumerate(paths):
        name = os.path.basename(path)
        tag = "" if len(paths) == 1 else f"[{idx + 1}/{len(paths)}] "

        def log(msg, _t=tag):
            line = f"{_t}{msg.strip()}"
            logs.append(line)
            print(line, flush=True)

        def prog(p, desc="", _idx=idx):
            base = _idx / len(paths)
            progress(base + p / len(paths), desc=f"{desc} ({idx+1}/{len(paths)})")

        log("开始")
        yield (live(),) + hold()
        try:
            got = {}

            def _asr(_p=path):
                if diar:
                    got["v"] = A.transcribe_diarized(
                        _p, num_speakers=SPK_COUNT.get(spk_num, 2), log=log,
                        progress=lambda *a, **k: None)
                else:
                    got["v"] = A.transcribe_file(_p, kind=kind, language=language, log=log,
                                                 progress=lambda *a, **k: None)

            for snap in spin(logs, _asr):
                yield (snap,) + hold()
            segs, info = got["v"]
        except Exception as exc:
            log(f"❌ 失败：{type(exc).__name__}: {exc}")
            traceback.print_exc()
            yield (live(),) + hold()
            continue
        if not segs:
            log("⚠️ 没有识别到语音内容（可能是纯音乐 / 静音 / 无音轨）")
            yield (live(),) + hold()
            continue

        # 勾了「区分说话人」：先把「说话人N：」前缀摘下来，后面交给 AI 的是干净文本
        spk_pre = [""] * len(segs)
        if diar:
            spk_pre = [m.group(1) if (m := SPK_RE.match(t)) else "" for t, _, _ in segs]
            segs = [(SPK_RE.sub("", t), s, e) for t, s, e in segs]
            log("说话人已分好；这次跳过 AI 重新断句和双语翻译，免得打乱说话人边界")
        yield (live(),) + hold()

        raw_segs = segs
        changes = []
        pr = None
        # 外语音频但没勾翻译：只提示一句，不替用户勾上（翻译要额外时间，该由用户自己决定）
        _src = str((info or {}).get("language") or "")
        if not do_trans and _src and not _src.startswith(("zh", "yue")):
            log(f"识别到{_LANG_CN.get(_src, _src)}，本次只转写；想要中文双语，"
                f"勾上「AI 翻译成中文」再跑一次")
        if do_proof or do_trans:
            try:
                pr = get_proofreader(log)
                okb = {}

                def _ensure(_pr=pr):
                    okb["v"] = _pr.ensure_server()

                for snap in spin(logs, _ensure, interval=0.5):
                    yield (snap,) + hold()
                if not okb.get("v"):
                    log("⚠️ 校对/翻译服务没起来，这次跳过 AI 校对与翻译")
                    pr = None
            except Exception as exc:
                log(f"⚠️ 校对/翻译服务启动失败：{type(exc).__name__}: {exc}")
                pr = None

        if do_proof and pr:
            try:
                    log("AI 校对中（逐句修正同音字、重复字、英文术语）…")
                    yield (live(),) + hold()
                    fixb = {}

                    def _fix():
                        fixb["v"] = pr.fix_segments(
                            segs, progress=lambda p, desc="": prog(0.85 + 0.08 * p, desc=desc or "AI 校对"))

                    for snap in spin(logs, _fix):
                        yield (snap,) + hold()
                    segs, changes = fixb["v"]
                    log(f"AI 校对完成：修正 {len(changes)} 处" if changes else "AI 校对完成：未发现需要修正的地方")
                    if changes:
                        lines = [f"===== {name} · AI 校对 {len(changes)} 处 ====="]
                        for c in changes:
                            lines.append(f"第 {c['index']+1} 句：{c['from']}  →  {c['to']}")
                        lines.append("")
                        lines.append(f"改前：{raw_segs[c['index']][0]}")
                        lines.append(f"改后：{segs[c['index']][0]}")
                        lines.append("")
                        all_proof.append("\n".join(lines))
                        pf = os.path.join(A.OUTPUT, os.path.splitext(os.path.basename(path))[0] +
                                          "_" + time.strftime("%Y%m%d_%H%M%S") + "_校对清单.txt")
                        with open(pf, "w", encoding="utf-8-sig") as f:
                            f.write("\n".join(lines))
                        downloads.append(pf)
                    # 重新断句：只调换行位置，一个字不动；校验不过就保持原样
                    # 这套提示词是给中文补标点用的，外语（英文等）不要套，套了会把 Whisper 的句级分段压成一行
                    if (info or {}).get("language") in ("zh", "yue") and not diar:
                        log("AI 重新断句（只调换行位置，不改字）…")
                        yield (live(),) + hold()
                        repb = {}

                        def _rep():
                            repb["v"] = pr.repunctuate(
                                segs, progress=lambda p, desc="": prog(0.93 + 0.07 * p, desc="AI 重新断句"))

                        for snap in spin(logs, _rep):
                            yield (snap,) + hold()
                        segs, _ok = repb["v"]
                        if len(segs) != len(raw_segs):
                            log(f"重新断句：{len(raw_segs)} 行 → {len(segs)} 行")
                        else:
                            log("重新断句：换行位置没有变化")
                    else:
                        log("源语言不是中文，跳过中文断句，保留 Whisper 自带的句级分段")
            except Exception as exc:
                log(f"⚠️ AI 校对出错（已跳过，保留原始识别结果）：{type(exc).__name__}: {exc}")
                traceback.print_exc()
                segs = raw_segs

        # AI 翻译成中文：源语言本身就是中文就跳过，不做无意义的往返
        zh = None
        if do_trans and pr and segs and not diar:
            src_lang = (info or {}).get("language") or ""
            if src_lang in ("zh", "yue"):
                log(f"识别语种是中文（{src_lang}），跳过翻译")
            else:
                log(f"AI 翻译成中文（{len(segs)} 句）…")
                yield (live(),) + hold()
                trb = {}

                def _tr():
                    trb["v"] = pr.translate([t for t, _, _ in segs],
                                            progress=lambda p, desc="": prog(0.97 + 0.03 * p, desc=desc or "AI 翻译"))

                for snap in spin(logs, _tr):
                    yield (snap,) + hold()
                zh = trb["v"]
                got_n = sum(1 for z in zh if z)
                log(f"翻译完成：{got_n}/{len(segs)} 句有译文" if got_n else "⚠️ 翻译没有产出，这轮只给原文")

        # 把说话人前缀拼回去，写出去的 txt / srt 就都带说话人了
        if diar and any(spk_pre):
            if len(spk_pre) == len(segs):
                segs = [(spk_pre[i] + t, s, e) for i, (t, s, e) in enumerate(segs)]
            else:
                log("⚠️ 说话人标注和语句行数对不上，这次不标说话人，建议重跑一遍")

        bi = bool(zh and any(zh))
        outs = A.save_all_bi(segs, zh, path, info) if bi else A.save_all(segs, path, info)
        pack = ["txt", "srt", "lrc", "tsv"] + (["src_txt", "src_srt", "zh_txt", "zh_srt"] if bi else [])
        downloads.extend([outs[k] for k in pack if outs.get(k)])
        if outs.get("json"):
            downloads.append(outs["json"])
        all_text.append(f"===== {name} =====")
        if bi:
            blk = []
            for i, (t, _, _) in enumerate(segs):
                blk.append(t)
                blk.append(zh[i] if (i < len(zh) and zh[i]) else NO_TRANS)
            all_text.append("\n".join(blk))
        else:
            all_text.append("\n".join(t for t, _, _ in segs))
        srt_content = open(outs["srt"], encoding="utf-8-sig").read()
        all_srt.append(f"===== {name} =====\n{srt_content}")
        lrc_content = open(outs["lrc"], encoding="utf-8-sig").read()
        all_lrc.append(f"===== {name} =====\n{lrc_content}")
        log(f"✅ {info['engine']}｜时长 {info['duration']:.1f}s｜耗时 {info['cost']:.1f}s"
            f"｜{len(segs)} 行字幕")
        _LAST.append({"name": name, "path": path, "segs": segs, "zh": zh or []})
        progress((idx + 1) / len(paths), desc="完成")

    total = time.time() - t_start
    _DOWNLOADS[:] = list(downloads)
    status = "\n".join(logs) + f"\n\n总耗时 {total:.1f}s｜结果保存在 output 文件夹"
    proof_text = "\n\n".join(all_proof) if all_proof else (
        "本次没有勾选 AI 校对，或校对后没有发现需要修改的地方。" if not do_proof else "校对完成，没有发现需要修改的地方。")
    yield status, "\n\n".join(all_text), "\n".join(all_srt), "\n".join(all_lrc), proof_text, downloads


def run_locked(*args, progress=gr.Progress()):
    """包一层 run()：任务一开始就把「开始识别」按灰、点不动，跑完（哪怕出错）再放开。

    识别短的三五秒、长的几十分钟，中途再点一次只是进队列，界面上却看不出「已经在跑了」，
    很容易以为没反应又点几下。校验类的提前返回（没拖文件、缺模型）也走这里，最多闪一下灰。
    """
    lock = gr.update(interactive=False)
    unlock = gr.update(interactive=True)
    last = None
    try:
        for frame in run(*args, progress=progress):
            last = frame
            yield frame + (lock,)
    except Exception as exc:
        traceback.print_exc()
        print(f"❌ 任务异常退出：{type(exc).__name__}: {exc}", flush=True)
        prev = list(last) if last else ["", "", "", "", "", []]
        prev[0] = (prev[0] + "\n" if prev[0] else "") + f"❌ 任务异常退出：{type(exc).__name__}: {exc}"
        yield tuple(prev) + (unlock,)
        return
    yield (last if last else ("", "", "", "", "", [])) + (unlock,)


_LAST = []   # 本进程最近一次识别结果：[{name, segs, zh}]，编辑保存时用来还原时间轴
_DOWNLOADS = []   # 本进程最近一次的产物列表，编辑保存后往里追加

# 双语稿里某句没翻译出来时的占位符。留着它，界面上的「原文一行、译文一行」才不会
# 因为缺了一行而整体错位；保存和导出时会把它当成空译文，不会写进成品文件。
NO_TRANS = "[未翻译]"

# 说话人前缀，形如「说话人1：」。只在勾了「区分说话人」时加在每句开头，
# 交给 AI 校对 / 翻译之前会先剥掉，免得模型把它当成正文改写。
SPK_RE = re.compile(r"^(说话人\d+：)")

# 下拉文案 → 分离时指定的人数；0 表示不指定，让模型自己判断
SPK_COUNT = {"两人": 2, "三人": 3, "四人": 4, "自动判断": 0}

# 语种代码 → 中文名，只用来在日志里说话
_LANG_CN = {"zh": "中文", "yue": "粤语", "en": "英文", "ja": "日文", "ko": "韩文",
            "ru": "俄文", "fr": "法文", "de": "德文", "es": "西班牙文", "it": "意大利文",
            "pt": "葡萄牙文", "ar": "阿拉伯文"}


def parse_bilingual(text, ref=None):
    """把界面文本拆回 [(文件名, [(原文, 译文), ...], 模式, 参考时间轴), ...]

    模式靠上次识别结果判断：那次出过译文就是双语（一句原文一行、一句译文一行），
    没出过译文就是单语（一行一句）。宁可把双语稿当单语拆成一句一句，
    也不把一份单语稿硬拼成假的原文/译文对。
    """
    ref = ref or {}
    blocks, name, lines = [], None, []
    for raw in text.splitlines():
        m = re.match(r"^={3,}\s*(.+?)\s*={3,}$", raw.strip())
        if m:
            if name is not None:
                blocks.append((name, lines))
            name, lines = m.group(1).strip(), []
        elif raw.strip():
            lines.append(raw.strip())
    if name is not None:
        blocks.append((name, lines))
    elif lines:
        blocks.append(("手工修改", lines))

    out = []
    for nm, ls in blocks:
        segs = (ref.get(nm) or {}).get("segs") or []
        mode = "bi" if (ref.get(nm) or {}).get("zh") else "mono"
        # 双语稿被删成只剩原文那么长，就按单语处理，避免错位配对
        if mode == "bi" and segs and len(ls) == len(segs):
            mode = "mono"
        if mode == "bi":
            pairs = [(ls[i], ls[i + 1] if i + 1 < len(ls) else "")
                     for i in range(0, len(ls), 2)]
            # 界面上的「[未翻译]」只是占位，成品文件里不该出现
            pairs = [(t, "" if z.strip() == NO_TRANS else z) for t, z in pairs]
        else:
            pairs = [(ln, "") for ln in ls]
        out.append((nm, pairs, mode, segs))
    return out


def _timeline(pairs, ref_segs):
    """给编辑后的句子配时间轴：句子数没变就沿用原来的，变过就按总时长均分"""
    n = len(pairs)
    if not n:
        return []
    if ref_segs and len(ref_segs) == n:
        return [(pairs[i][0], ref_segs[i][1], ref_segs[i][2], pairs[i][1]) for i in range(n)]
    s0 = ref_segs[0][1] if ref_segs else 0.0
    e0 = ref_segs[-1][2] if ref_segs else float(n)
    span = max(e0 - s0, 0.1) / n
    return [(pairs[i][0], s0 + i * span, s0 + (i + 1) * span, pairs[i][1]) for i in range(n)]


def _fmt_segs_body(segs):
    """segs[(原文, 起, 止, 译文)] → (SRT 正文, LRC 正文, 双语行, 原文行, 译文行)
    SRT 编号每个文件都从 1 开始，不跟上一个文件连号"""
    bi, src, zh, srt, lrc = [], [], [], [], []
    for n, (t, s, e, z) in enumerate(segs, 1):
        src.append(t)
        bi.append(t)
        srt += [str(n), f"{A.fmt_ts(s)} --> {A.fmt_ts(e)}", t] + ([z] if z else []) + [""]
        lrc.append(f"{A.fmt_lrc(s)}{t}")
        if z:
            bi.append(z)
            zh.append(z)
            lrc.append(f"{A.fmt_lrc(s)}{z}")
    return "\n".join(srt), "\n".join(lrc), bi, src, zh


def save_edited(text):
    """保存界面上的编辑结果：双语 / 原文 / 译文 txt，外加真正写盘的 srt 与 lrc"""
    if not text or not text.strip():
        return "框里是空的，没有可保存的内容", gr.update(), gr.update(), gr.update(), ""

    ref = {b["name"]: b for b in _LAST}
    blocks = parse_bilingual(text, ref)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    saved, total, srt_all, lrc_all = [], 0, [], []
    kinds = []       # 实际写出的文件类型，提示里按真实结果说
    no_ref = 0
    reshaped = 0     # 句数和识别记录对不上（用户增删过行）的段数

    def _kind(k):
        if k not in kinds:
            kinds.append(k)

    for name, pairs, mode, segs_ref in blocks:
        if not pairs:
            continue
        base = os.path.splitext(os.path.basename(name))[0] or "手工修改"
        segs = _timeline(pairs, segs_ref)
        if name not in ref:
            no_ref += 1
        elif segs_ref and len(pairs) != len(segs_ref):
            reshaped += 1
        total += len(segs)

        srt_body, lrc_body, bi, src, zh = _fmt_segs_body(segs)
        for tag, lines in (("双语", bi), ("原文", src), ("译文", zh)):
            if not lines:
                continue
            if tag == "双语" and not zh:      # 单语稿没有对照，双语文件等于原文，不重复写
                continue
            p = os.path.join(A.OUTPUT, f"{base}_{stamp}_{tag}.txt")
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write("\n".join(lines) + "\n")
            saved.append(p)
            _kind(tag)
        for ext, tag, body in ((".srt", "字幕", srt_body), (".lrc", "歌词", lrc_body)):
            if not body:
                continue
            p = os.path.join(A.OUTPUT, f"{base}_{stamp}{ext}")
            with open(p, "w", encoding="utf-8-sig") as f:
                f.write(body.rstrip() + "\n")
            saved.append(p)
            _kind(tag)

        srt_all.append(f"===== {name} =====\n{srt_body}")
        lrc_all.append(f"===== {name} =====\n{lrc_body}")

    if not total:
        return "框里是空的，没有可保存的内容", gr.update(), gr.update(), gr.update(), ""

    # 保存出来的文件也挂到"生成文件"页签里，跟识别产物放一起
    for p in saved:
        if p not in _DOWNLOADS:
            _DOWNLOADS.append(p)

    msg = f"已保存 · {len(saved)} 个文件（{' / '.join(kinds)}），{total} 句，都在 output 目录"
    if no_ref:
        msg += f"。其中 {no_ref} 段没有识别记录，时间轴按总时长均分"
    if reshaped:
        msg += f"。{reshaped} 段的句数和识别记录不同，时间轴按该段总时长均分"

    # 顺手把主文件（有译文就是双语，没有就是原文）交给前端下载
    dl = ""
    for suffix in ("_双语.txt", "_原文.txt", ".txt"):
        for p in saved:
            if p.endswith(suffix):
                dl = p
                break
        if dl:
            break
    return msg, "\n".join(srt_all), "\n".join(lrc_all), list(_DOWNLOADS), dl


def save_view(content, ext):
    """把 SRT / LRC 页签里当前看到的内容存成文件，返回路径给前端下载"""
    lines = [ln for ln in (content or "").splitlines() if not ln.startswith("===== ")]
    body = "\n".join(lines).strip()
    if not body:
        return "页签里还没有内容", "", list(_DOWNLOADS)

    stem = "听写台"
    if _LAST and _LAST[-1].get("name"):
        stem = os.path.splitext(os.path.basename(_LAST[-1]["name"]))[0] or stem
    tag = "字幕" if ext == "srt" else "歌词"
    p = os.path.join(A.OUTPUT, f"{stem}_{tag}_{time.strftime('%Y%m%d_%H%M%S')}.{ext}")
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write(body + "\n")
    if p not in _DOWNLOADS:
        _DOWNLOADS.append(p)
    return "已保存并下载", p, list(_DOWNLOADS)


def clip_by_text(text, gap_label="0.3 秒（紧凑）"):
    """按文字稿剪音频：界面上删掉的行，对应那一段从录音里剪掉，剩下的重新拼成一条

    返回 (状态说明, 试听音频, wav 路径, m4a 路径, 文件列表)
    """
    keep_files = list(_DOWNLOADS)
    if not _LAST:
        return ("还没有识别记录：先跑一次识别，字幕时间轴就是剪辑的依据", None, "", "", keep_files)
    blk = _LAST[-1]
    src = blk.get("path") or ""
    if not src or not os.path.exists(src):
        return ("找不到这段录音的原始文件了（可能被移走或改名），重新拖进来跑一次识别再来剪辑",
                None, "", "", keep_files)

    ref = {b["name"]: b for b in _LAST}
    blocks = parse_bilingual(text or "", ref)
    pairs, used = [], blk["name"]
    for nm, ps, _mode, _r in blocks:        # 认准最后识别的那一段，多段稿子也能挑对
        if nm == blk["name"] and ps:
            pairs = ps
            break
    if not pairs and blocks:
        nm, ps, _mode, _r = blocks[-1]
        pairs = ps
        used = blk["name"] if nm in ("手工修改", "") else nm
    cur_lines = [p[0] for p in pairs if p[0].strip()]
    if not cur_lines:
        return ("文字稿是空的，没有可剪的东西", None, "", "", keep_files)

    gap, keep_gaps = {"0.3 秒（紧凑）": (0.3, False), "0.5 秒": (0.5, False),
                      "1.0 秒": (1.0, False), "保留原停顿": (0.3, True)}.get(gap_label, (0.3, False))
    try:
        r = E.export(src, cur_lines, blk["segs"], A.OUTPUT, gap=gap, keep_gaps=keep_gaps, log=print)
    except Exception as exc:
        traceback.print_exc()
        return (f"剪辑失败：{type(exc).__name__}: {exc}", None, "", "", keep_files)

    # 新的时间轴也写成字幕，跟剪好的音频放一起，改名时两边对得上
    srt = os.path.splitext(r["paths"]["wav"])[0] + ".srt"
    try:
        A.write_srt(r["segs"], srt)
        r["paths"]["srt"] = srt
    except Exception as exc:
        print(f"⚠️ 字幕没写出来：{exc}", flush=True)

    for p in r["paths"].values():
        if p not in _DOWNLOADS:
            _DOWNLOADS.append(p)

    saved = r["orig_dur"] - r["new_dur"]
    msg = (f"{used}：保留 {r['kept']} 句，剪掉 {r['dropped']} 段｜"
           f"{r['orig_dur']:.1f}s → {r['new_dur']:.1f}s（少了 {saved:.1f}s）")
    if r["extras"]:
        msg += f"｜有 {len(r['extras'])} 行是新写的，没有对应的音频，已跳过"
    msg += "｜文件：" + " / ".join(os.path.basename(p) for p in r["paths"].values()) + "，都在 output 目录"
    if not r["dropped"]:
        msg += "｜一行都没删，这次只是把句间静默按选定间隔压掉了"
    return msg, r["paths"]["wav"], r["paths"].get("wav", ""), r["paths"].get("m4a", ""), list(_DOWNLOADS)


def translate_current(cur_log, cur_text=None):
    """只翻译：默认翻界面框里正在编辑的文本，没有就翻上一次识别结果，都不重跑识别。
    时间轴沿用原句；句子数变过就按该段的总时长均分。翻完重写 txt / srt / lrc。"""
    logs = [l for l in (cur_log or "").splitlines() if l.strip()]
    while logs and (logs[-1].startswith("总耗时") or logs[-1].startswith("识别到")
                    or logs[-1].startswith("结果已更新")):
        logs.pop()

    def log(m):
        logs.append(str(m).strip())
        print(m, flush=True)

    def snap():
        return "\n".join(logs[-9:])

    def keep():
        return (gr.update(),) * 4

    # 优先翻界面里编辑过的文本；框里是空的才退回上次识别结果
    ref = {b["name"]: b for b in _LAST}
    src_blocks = []          # [(名字, [(原文, 旧译文)], 参考时间轴)]
    from_text = False
    if cur_text and cur_text.strip():
        for nm, pairs, _mode, segs_ref in parse_bilingual(cur_text, ref):
            if pairs:
                src_blocks.append((nm, pairs, segs_ref))
        from_text = bool(src_blocks)
    if not src_blocks:
        for b in _LAST:
            if b.get("segs"):
                src_blocks.append((b["name"], [(t, "") for (t, _, _) in b["segs"]], b["segs"]))
    if not src_blocks:
        log("⚠️ 还没有识别结果，先跑一次识别，再来点这个按钮")
        yield (snap(),) + keep()
        return

    total = sum(len(p) for _, p, _ in src_blocks)
    log(f"只翻译{'当前编辑的文本' if from_text else '上次识别结果'}（{total} 句），识别不重跑")
    yield (snap(),) + keep()

    pr = get_proofreader(log)
    texts_all = [t for _, pairs, _ in src_blocks for (t, _z) in pairs]
    box = {}

    def work():
        if not pr.ensure_server():
            raise RuntimeError("校对服务没起来")
        box["zh"] = pr.translate(texts_all)

    try:
        for s in spin(logs, work):
            yield (s,) + keep()
    except Exception as exc:
        log(f"⚠️ 翻译失败：{type(exc).__name__}: {exc}")
        traceback.print_exc()
        yield (snap(),) + keep()
        return

    zh_all = box.get("zh") or []
    if len(zh_all) != len(texts_all):
        log("⚠️ 译文条数和原文对不上，这次不写文件")
        yield (snap(),) + keep()
        return

    text_parts, srt_parts, lrc_parts, new_files, new_last = [], [], [], [], []
    k = 0
    for name, pairs, segs_ref in src_blocks:
        segs4 = _timeline(pairs, segs_ref)
        n = len(segs4)
        zh = zh_all[k:k + n]
        k += n
        segs3 = [(t, s, e) for (t, s, e, _z) in segs4]
        _old = next((b for b in _LAST if b["name"] == name), {})
        new_last.append({"name": name, "path": _old.get("path", ""), "segs": segs3, "zh": zh})
        try:
            outs = A.save_all_bi(segs3, zh, name)
        except Exception as exc:
            log(f"⚠️ 写文件失败：{type(exc).__name__}: {exc}")
            outs = {}
        for key in ("txt", "srt", "lrc", "tsv", "json",
                    "src_txt", "src_srt", "zh_txt", "zh_srt"):
            p = outs.get(key)
            if p and p not in _DOWNLOADS:
                _DOWNLOADS.append(p)
            if p:
                new_files.append(p)
        blk = []
        for i, (t, _, _) in enumerate(segs3):
            blk.append(t)
            blk.append(zh[i] if (i < len(zh) and zh[i]) else NO_TRANS)
        text_parts.append(f"===== {name} =====\n" + "\n".join(blk))
        if outs.get("srt"):
            srt_parts.append(f"===== {name} =====\n"
                             + open(outs["srt"], encoding="utf-8-sig").read())
        if outs.get("lrc"):
            lrc_parts.append(f"===== {name} =====\n"
                             + open(outs["lrc"], encoding="utf-8-sig").read())

    # 让后续的保存、再翻译都基于刚翻好的这一版
    _LAST[:] = new_last
    got = sum(1 for z in zh_all if z)
    log(f"翻译完成：{got}/{len(zh_all)} 句有译文")
    status = "\n".join(logs) + "\n\n识别结果没重跑，译文已补进文字稿 / 字幕 / 歌词"
    yield status, "\n\n".join(text_parts), "\n".join(srt_parts), "\n".join(lrc_parts), list(_DOWNLOADS)


APPBAR = """
<div class="appbar">
  <div class="brand">
    <div class="logo">
      <svg viewBox="0 0 24 24" fill="none" stroke="#ffffff" stroke-width="2"
           stroke-linecap="round" stroke-linejoin="round">
        <path d="M4 10v4M8 7v10M12 4v16M16 7v10M20 10v4"/>
      </svg>
    </div>
    <div>
      <div class="app-name">听写台</div>
      <div class="app-sub">本地离线运行 · Paraformer + Whisper · 音频不出本机</div>
    </div>
  </div>
  <div class="badge">LOCAL · 127.0.0.1</div>
</div>
"""

SEC = '<div class="sec{}">{}</div>'


with gr.Blocks(title="听写台", analytics_enabled=False) as demo:
    gr.HTML(APPBAR)

    with gr.Row(equal_height=False, elem_classes=["workspace"]):
        # ---------- 左：输入与设置 ----------
        with gr.Column(scale=0, min_width=380, elem_classes=["side"]):
            with gr.Column(variant="panel", elem_classes=["blockpanel"]):
                gr.HTML(SEC.format(" first", "输入"), elem_classes=["sechead"])
                files = gr.File(
                    show_label=False,
                    file_count="multiple",
                    file_types=FILE_TYPES,
                    height=118,
                    elem_classes=["dropzone"],
                )
            with gr.Column(variant="panel", elem_classes=["blockpanel"]):
                gr.HTML(SEC.format("", "识别设置"), elem_classes=["sechead"])
                engine = gr.Radio(
                    ["自动检测语种", "Paraformer · 中文", "Whisper large-v3 · 多语种"],
                    value="自动检测语种",
                    show_label=False,
                    elem_classes=["optlist"],
                )
                lang = gr.Dropdown(["自动", "中文", "英文", "日文", "韩文"], value="自动",
                                   label="Whisper 语种", elem_classes=["langsel"])
                diar_cb = gr.Checkbox(
                    value=False,
                    label="区分说话人（通话 / 对话录音）",
                    elem_classes=["checkrow"],
                )
                spk_num = gr.Dropdown(
                    ["两人", "三人", "四人", "自动判断"],
                    value="两人",
                    label="说话人数",
                    elem_classes=["langsel"],
                    visible=False,
                )
            with gr.Column(variant="panel", elem_classes=["blockpanel"]):
                gr.HTML(SEC.format("", "后处理"), elem_classes=["sechead"])
                proof_cb = gr.Checkbox(
                    value=True,
                    label="AI 校对（修正同音字、术语）",
                    elem_classes=["checkrow"],
                )
                trans_cb = gr.Checkbox(
                    value=False,
                    label="AI 翻译成中文（双语对照）",
                    elem_classes=["checkrow"],
                )
                gr.HTML(
                    '<div class="hint">本地模型逐句校正，不改说法；首次需加载约 5 GB 显存。'
                    '勾选翻译后，每句下方多一行中文译文，源语言是中文时自动跳过。</div>',
                    elem_classes=["hintbox"],
                )
                btn = gr.Button("开始识别", variant="primary", elem_classes=["full-btn"])
            gr.HTML(
                '<div class="hint">首次识别需加载模型，之后同引擎几乎零等待。'
                '结果文件写入 output 目录，文件名含原始文件名与时间戳。</div>',
                elem_classes=["hintbox", "foothint"],
            )

        # ---------- 右：工作区 ----------
        with gr.Column(scale=1):
            with gr.Column(variant="panel", elem_classes=["blockpanel"]):
                gr.HTML(SEC.format(" first", "运行日志"), elem_classes=["sechead"])
                status_box = gr.Textbox(show_label=False, lines=8, max_lines=8,
                                        interactive=False, elem_classes=["logbox"],
                                        placeholder="等待任务…")

            with gr.Column(variant="panel", elem_classes=["blockpanel"]):
                with gr.Tabs():
                    with gr.Tab("文字稿"):
                        with gr.Row(elem_classes=["tbaractions"]):
                            save_info = gr.Markdown("", scale=0, elem_classes=["saveinfo"],
                                                    container=False)
                            trans_btn = gr.Button("", size="sm", scale=0,
                                                  elem_classes=["iconbtn", "iconbtn-trans"])
                            copy_text = gr.Button("", size="sm", scale=0,
                                                  elem_classes=["iconbtn", "iconbtn-copy"])
                            save_btn = gr.Button("", size="sm", scale=0,
                                                 elem_classes=["iconbtn", "iconbtn-save"])
                        text_out = gr.Textbox(show_label=False, lines=12,
                                              elem_classes=["scrollbox"], interactive=True,
                                              placeholder="识别结果会出现在这里，可以直接编辑。")
                    with gr.Tab("SRT 字幕"):
                        with gr.Row(elem_classes=["tbaractions"]):
                            srt_info = gr.Markdown("", scale=0, elem_classes=["saveinfo"],
                                                   container=False)
                            copy_srt = gr.Button("", size="sm", scale=0,
                                                 elem_classes=["iconbtn", "iconbtn-copy", "iconbtn-copy-srt"])
                            dl_srt = gr.Button("", size="sm", scale=0,
                                               elem_classes=["iconbtn", "iconbtn-save", "iconbtn-dl-srt"])
                        srt_out = gr.Textbox(show_label=False, lines=12,
                                             elem_classes=["scrollbox"], interactive=False)
                    with gr.Tab("LRC 歌词"):
                        with gr.Row(elem_classes=["tbaractions"]):
                            lrc_info = gr.Markdown("", scale=0, elem_classes=["saveinfo"],
                                                   container=False)
                            copy_lrc = gr.Button("", size="sm", scale=0,
                                                 elem_classes=["iconbtn", "iconbtn-copy", "iconbtn-copy-lrc"])
                            dl_lrc = gr.Button("", size="sm", scale=0,
                                               elem_classes=["iconbtn", "iconbtn-save", "iconbtn-dl-lrc"])
                        lrc_out = gr.Textbox(show_label=False, lines=12,
                                             elem_classes=["scrollbox"], interactive=False)
                    with gr.Tab("校对清单"):
                        with gr.Row(elem_classes=["tbaractions"]):
                            copy_proof = gr.Button("", size="sm", scale=0,
                                                   elem_classes=["iconbtn", "iconbtn-copy", "iconbtn-copy-proof"])
                        proof_out = gr.Textbox(show_label=False, lines=12,
                                               elem_classes=["scrollbox"], interactive=False)
                    with gr.Tab("生成文件"):
                        dl_out = gr.Files(label="TXT / SRT / LRC / TSV / JSON / 校对清单",
                                          elem_classes=["fileout"])
                    with gr.Tab("剪辑音频"):
                        gr.HTML(
                            '<div class="hint">用法：在「文字稿」页签里删掉不要的行（空音、吞字、说废的段落），'
                            '回到这里点按钮——被删掉的那几行，对应的音频段会被剪掉，剩下的按下面的间隔重新拼成一条，'
                            '句间静默一并压掉，字幕时间轴跟着重算。</div>',
                            elem_classes=["hintbox"],
                        )
                        clip_gap = gr.Dropdown(
                            ["0.3 秒（紧凑）", "0.5 秒", "1.0 秒", "保留原停顿"],
                            value="0.3 秒（紧凑）", label="句间停顿",
                            elem_classes=["langsel"],
                        )
                        clip_btn = gr.Button("按文字稿剪辑并导出", variant="primary",
                                             elem_classes=["full-btn"])
                        clip_info = gr.Markdown("", elem_classes=["clipinfo"], container=False)
                        clip_player = gr.Audio(label="剪辑结果（可直接试听）", type="filepath",
                                               elem_classes=["clipplayer"])
                        with gr.Row():
                            dl_wav = gr.Button("下载 WAV", size="sm")
                            dl_m4a = gr.Button("下载 M4A", size="sm")
                        clip_wav = gr.Textbox(value="", visible=False, show_label=False)
                        clip_m4a = gr.Textbox(value="", visible=False, show_label=False)

    dl_path = gr.Textbox(value="", visible=False, show_label=False)   # 刚存好的文件路径，交给前端触发下载

    btn.click(run_locked, inputs=[files, engine, lang, proof_cb, trans_cb, diar_cb, spk_num],
              outputs=[status_box, text_out, srt_out, lrc_out, proof_out, dl_out, btn],
              show_progress="hidden"
              ).then(lambda: None, js=SCROLL_LOG_JS, inputs=None, outputs=[])

    # 勾了「区分说话人」才需要选人数，没勾就收起来，别占版面
    diar_cb.change(lambda v: gr.update(visible=bool(v)), inputs=[diar_cb], outputs=[spk_num])

    # 四个页签的复制按钮：只复制正文，不带 ===== 文件名 ===== 那行
    for _btn, _box in ((copy_text, text_out), (copy_srt, srt_out),
                       (copy_lrc, lrc_out), (copy_proof, proof_out)):
        _btn.click(fn=lambda x: x, js=COPY_JS, inputs=[_box], outputs=[])

    # 保存文字稿：写全套文件，顺手把主文件下载下来
    save_btn.click(save_edited, inputs=[text_out],
                   outputs=[save_info, srt_out, lrc_out, dl_out, dl_path]
                   ).then(lambda p: p, js=DOWNLOAD_JS, inputs=[dl_path], outputs=[dl_path])

    # 字幕 / 歌词页签：把当前看到的内容存成文件并下载
    dl_srt.click(lambda c: save_view(c, "srt"), inputs=[srt_out],
                 outputs=[srt_info, dl_path, dl_out]
                 ).then(lambda p: p, js=DOWNLOAD_JS, inputs=[dl_path], outputs=[dl_path])
    dl_lrc.click(lambda c: save_view(c, "lrc"), inputs=[lrc_out],
                 outputs=[lrc_info, dl_path, dl_out]
                 ).then(lambda p: p, js=DOWNLOAD_JS, inputs=[dl_path], outputs=[dl_path])

    # 剪辑音频：文字稿里删了哪几行，就剪掉哪几段，剪完给一段能试听的
    clip_btn.click(clip_by_text, inputs=[text_out, clip_gap],
                   outputs=[clip_info, clip_player, clip_wav, clip_m4a, dl_out],
                   show_progress="hidden")
    dl_wav.click(lambda p: p, inputs=[clip_wav], outputs=[dl_path]
                 ).then(lambda p: p, js=DOWNLOAD_JS, inputs=[dl_path], outputs=[dl_path])
    dl_m4a.click(lambda p: p, inputs=[clip_m4a], outputs=[dl_path]
                 ).then(lambda p: p, js=DOWNLOAD_JS, inputs=[dl_path], outputs=[dl_path])

    # 只翻译：翻界面上编辑过的文本，不重跑识别
    trans_btn.click(translate_current, inputs=[status_box, text_out],
                    outputs=[status_box, text_out, srt_out, lrc_out, dl_out],
                    show_progress="hidden"
                    ).then(lambda: None, js=SCROLL_LOG_JS, inputs=None, outputs=[])


if __name__ == "__main__":
    demo.queue().launch(
        server_name="127.0.0.1",
        server_port=int(os.environ.get("ASR_PORT", "7860")),
        inbrowser=not os.environ.get("NO_BROWSER"),
        show_error=True,
        allowed_paths=[A.OUTPUT, A.INPUT],
        css=CSS,
        theme=gr.themes.Soft(primary_hue=gr.themes.colors.emerald,
                             neutral_hue=gr.themes.colors.gray),
    )
