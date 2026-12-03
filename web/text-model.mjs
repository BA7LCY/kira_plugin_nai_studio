// 字符上限按 Unicode 码点计数；未配对的代理字符不能作为有效文本保存。
export const textLength = text => [...text].length;
export const boundedText = (text, maximum) => typeof text === "string" && !/[\uD800-\uDFFF]/u.test(text) && textLength(text) <= maximum;
